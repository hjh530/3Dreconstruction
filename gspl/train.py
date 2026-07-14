#!/usr/bin/env python3
"""gspl: gsplat with DefaultStrategy, standard Adam, optional pose-opt."""
import argparse, copy, json, math, os, sys
from dataclasses import dataclass
from random import randint
import cv2
import numpy as np
import torch
from tqdm import tqdm

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _proj)
sys.path.insert(0, os.path.join(_proj, "gaussian-splatting"))

from scene import Scene, GaussianModel
from arguments import ModelParams, OptimizationParams
from utils.general_utils import safe_state, get_expon_lr_func
from utils.loss_utils import l1_loss, ssim
from utils.image_utils import psnr
from lpipsPyTorch import lpips as lpips_fn

from gsplat import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy
from gsplat.strategy.ops import remove
from gspl.camera_opt import CameraOptModule, CameraOptModuleMLP


GSPL_DEPTH_PARAMS_NAME = "depth_params_gspl.json"


@dataclass
class MCMCStrategyFlex(MCMCStrategy):
    """MCMCStrategy with configurable growth factor."""
    growth_factor: float = 1.05  # default: 5% growth per refine step

    @torch.no_grad()
    def _add_new_gs(self, params, optimizers, binoms):
        current_n_points = len(params["means"])
        n_target = min(self.cap_max, int(self.growth_factor * current_n_points))
        n_gs = max(0, n_target - current_n_points)
        if n_gs > 0:
            from gsplat.strategy.ops import sample_add
            sample_add(
                params=params,
                optimizers=optimizers,
                state={},
                n=n_gs,
                binoms=binoms,
                min_opacity=self.min_opacity,
            )
        return n_gs


@torch.no_grad()
def trim_contrib_prune(gs_params, gs_opts, prune_ratio=0.1):
    """TrimGS: prune bottom prune_ratio by contribution = sigmoid(opacity) × max(exp(scales))."""
    opacities = torch.sigmoid(gs_params["opacities"].flatten())
    scales = torch.exp(gs_params["scales"]).max(dim=1).values
    scores = opacities * scales
    threshold = torch.quantile(scores, prune_ratio)
    mask = scores <= threshold
    n_prune = mask.sum().item()
    if n_prune > 0:
        remove(params=gs_params, optimizers=gs_opts, state={}, mask=mask)
    return n_prune


def render_gaussians(vc, gaussians):
    """Single-camera gsplat render → rgb, depth, info. Uses pre-cached K if available."""
    w2c = vc.world_view_transform.T

    if not hasattr(vc, '_K'):
        W, H = int(vc.image_width), int(vc.image_height)
        fx = 0.5 * W / math.tan(0.5 * vc.FoVx)
        fy = 0.5 * H / math.tan(0.5 * vc.FoVy)
        vc._K = torch.tensor([[fx,0,W/2.],[0,fy,H/2.],[0,0,1.]],
                              device=w2c.device, dtype=w2c.dtype).unsqueeze(0)

    m = gaussians.get_xyz
    q = gaussians.get_rotation
    s = gaussians.get_scaling
    o = gaussians.get_opacity.squeeze(-1)
    f = gaussians.get_features

    # Single rasterization pass: RGB+D (depth is last channel)
    # packed=False: faster per gsplat docs (more memory, less kernel overhead)
    colors, _, info = rasterization(
        means=m, quats=q, scales=s, opacities=o, colors=f,
        viewmats=w2c.unsqueeze(0), Ks=vc._K,
        width=int(vc.image_width), height=int(vc.image_height),
        sh_degree=3, render_mode="RGB+D", packed=False)

    rgb = colors[0, ..., :3].permute(2, 0, 1)
    depth = colors[0, ..., 3:4].permute(2, 0, 1)
    info["width"] = int(vc.image_width); info["height"] = int(vc.image_height); info["n_cameras"] = 1
    return rgb, depth, info


def _image_stem(name):
    return os.path.splitext(os.path.basename(name))[0]


def _load_depth_png(path):
    depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        return None
    if depth.ndim != 2:
        depth = depth[..., 0]
    return depth.astype(np.float32) / 65535.0


def _robust_scale_offset(src, dst):
    src_med = np.median(src)
    dst_med = np.median(dst)
    src_dev = np.mean(np.abs(src - src_med))
    dst_dev = np.mean(np.abs(dst - dst_med))
    if src_dev <= 1e-8:
        return 0.0, 0.0
    scale = dst_dev / src_dev
    offset = dst_med - src_med * scale
    return float(scale), float(offset)


def _load_or_create_gspl_depth_params(source_path, depths_name):
    depths_dir = os.path.join(source_path, depths_name)
    sparse_dir = os.path.join(source_path, "sparse", "0")
    out_path = os.path.join(sparse_dir, GSPL_DEPTH_PARAMS_NAME)

    if os.path.exists(out_path):
        with open(out_path, "r") as f:
            params = json.load(f)
        print(f"Loaded gspl metric depth params: {out_path}")
        return params

    from utils.read_write_model import read_model, qvec2rotmat

    cameras, images, points3D = read_model(sparse_dir, ext=".bin")
    params = {}
    valid_count = 0

    for image in images.values():
        stem = _image_stem(image.name)
        png_path = os.path.join(depths_dir, stem + ".png")
        mono_depth = _load_depth_png(png_path)
        if mono_depth is None:
            params[stem] = {"scale": 0.0, "offset": 0.0}
            continue

        point_ids = np.asarray(image.point3D_ids)
        xy = np.asarray(image.xys, dtype=np.float32)
        valid = point_ids >= 0
        point_ids = point_ids[valid]
        xy = xy[valid]

        xyz = []
        xy_valid = []
        for pid, pxy in zip(point_ids, xy):
            point = points3D.get(int(pid))
            if point is not None:
                xyz.append(point.xyz)
                xy_valid.append(pxy)

        if len(xyz) < 10:
            params[stem] = {"scale": 0.0, "offset": 0.0}
            continue

        xyz = np.asarray(xyz, dtype=np.float64)
        xy_valid = np.asarray(xy_valid, dtype=np.float32)
        R = qvec2rotmat(image.qvec)
        t = np.asarray(image.tvec, dtype=np.float64)
        cam_xyz = xyz @ R.T + t
        metric_depth = cam_xyz[:, 2]

        cam = cameras[image.camera_id]
        png_h, png_w = mono_depth.shape
        maps = xy_valid.copy()
        maps[:, 0] *= png_w / cam.width
        maps[:, 1] *= png_h / cam.height
        in_bounds = (
            (maps[:, 0] >= 0) & (maps[:, 0] < png_w) &
            (maps[:, 1] >= 0) & (maps[:, 1] < png_h) &
            (metric_depth > 0)
        )
        if in_bounds.sum() < 10 or np.ptp(metric_depth[in_bounds]) <= 1e-6:
            params[stem] = {"scale": 0.0, "offset": 0.0}
            continue

        mono_sampled = cv2.remap(
            mono_depth,
            maps[in_bounds, 0],
            maps[in_bounds, 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )[..., 0]
        scale, offset = _robust_scale_offset(mono_sampled, metric_depth[in_bounds])
        params[stem] = {"scale": scale, "offset": offset}
        if scale > 0:
            valid_count += 1

    with open(out_path, "w") as f:
        json.dump(params, f, indent=2)
    print(f"Saved gspl metric depth params: {out_path} ({valid_count}/{len(images)} valid)")
    return params


def _attach_gspl_metric_depths(cameras, source_path, depths_name):
    if not depths_name:
        return

    depths_dir = os.path.join(source_path, depths_name)
    if not os.path.isdir(depths_dir):
        print(f"gspl depth regularization disabled: no depth dir at {depths_dir}")
        return

    params = _load_or_create_gspl_depth_params(source_path, depths_name)
    valid_scales = np.array([v["scale"] for v in params.values() if v["scale"] > 0], dtype=np.float32)
    med_scale = float(np.median(valid_scales)) if valid_scales.size else 0.0

    loaded = 0
    for cam in cameras:
        stem = _image_stem(cam.image_name)
        param = params.get(stem)
        depth = _load_depth_png(os.path.join(depths_dir, stem + ".png"))
        if param is None or depth is None or param["scale"] <= 0:
            cam.depth_reliable = False
            continue

        scale = float(param["scale"])
        reliable = med_scale <= 0 or (0.2 * med_scale <= scale <= 5.0 * med_scale)
        if not reliable:
            cam.depth_reliable = False
            continue

        depth = depth * scale + float(param["offset"])
        depth[depth < 0] = 0
        depth = cv2.resize(depth, (int(cam.image_width), int(cam.image_height)))

        conf_path = os.path.join(depths_dir, stem + "_conf.png")
        conf = _load_depth_png(conf_path)
        if conf is None:
            conf = np.ones_like(depth, dtype=np.float32)
        else:
            conf = cv2.resize(conf, (int(cam.image_width), int(cam.image_height)))

        device = cam.original_image.device
        cam.invdepthmap = torch.from_numpy(depth[None]).float().to(device)
        cam.depth_mask = torch.from_numpy(conf).float().to(device)
        cam.depth_reliable = True
        loaded += 1

    print(f"gspl metric depth regularization: {loaded}/{len(cameras)} cameras loaded")


def training(dataset, opt, testing_iters, saving_iters):
    os.makedirs(dataset.model_path, exist_ok=True)

    # Optionally swap sparse/0 with another subdirectory (e.g. sparse/1 for VGGT-only input)
    colmap_subdir = getattr(opt, 'colmap_subdir', '0')
    sparse_base = os.path.join(dataset.source_path, "sparse")
    sparse0 = os.path.join(sparse_base, "0")
    sparse_swap = os.path.join(sparse_base, colmap_subdir) if colmap_subdir != "0" else None
    spar0_bak = os.path.join(sparse_base, "_0_bak")
    if sparse_swap and os.path.isdir(sparse_swap) and colmap_subdir != "0":
        os.rename(sparse0, spar0_bak)
        os.rename(sparse_swap, sparse0)

    gspl_depths = dataset.depths
    dataset.depths = ""
    g = GaussianModel(dataset.sh_degree, "default")  # force default Adam
    scene = Scene(dataset, g)
    dataset.depths = gspl_depths

    # Restore sparse directories after training
    def _restore_sparse():
        if sparse_swap and os.path.isdir(sparse0):
            os.rename(sparse0, sparse_swap)
            os.rename(spar0_bak, sparse0)
    g.training_setup(opt)

    # Optimizers: each param must map to a single-group optimizer (gsplat requirement)
    g.opt_means = torch.optim.Adam([g._xyz], lr=opt.position_lr_init, eps=1e-15)
    g.opt_scales = torch.optim.Adam([g._scaling], lr=opt.scaling_lr, eps=1e-15)
    g.opt_quats = torch.optim.Adam([g._rotation], lr=opt.rotation_lr, eps=1e-15)
    g.opt_opacities = torch.optim.Adam([g._opacity], lr=opt.opacity_lr, eps=1e-15)
    g.opt_sh0 = torch.optim.Adam([g._features_dc], lr=opt.feature_lr, eps=1e-15)
    g.opt_shN = torch.optim.Adam([g._features_rest], lr=opt.feature_lr, eps=1e-15)

    # gsplat strategy
    strategy_type = getattr(opt, 'strategy', 'default')
    if strategy_type == 'mcmc':
        strategy = MCMCStrategyFlex(cap_max=opt.mcmc_cap_max,
                                    growth_factor=opt.mcmc_growth_factor,
                                    noise_lr=opt.mcmc_noise_lr,
                                    refine_every=opt.mcmc_refine_every,
                                    refine_start_iter=opt.densify_from_iter,
                                    refine_stop_iter=opt.densify_until_iter,
                                    verbose=False)
    else:
        strategy = DefaultStrategy(refine_start_iter=opt.densify_from_iter,
                                   refine_stop_iter=opt.densify_until_iter)
    gs_opts = {"means": g.opt_means, "scales": g.opt_scales, "quats": g.opt_quats,
               "opacities": g.opt_opacities, "sh0": g.opt_sh0, "shN": g.opt_shN}
    ss = strategy.initialize_state(scene.cameras_extent) if strategy_type == 'default' else strategy.initialize_state()

    # Depth loss weight schedule (matches 3DGS)
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final,
                                         max_steps=opt.iterations)

    # Pose opt
    po, po_opt = None, None
    if getattr(opt, 'pose_opt', False):
        n_cams = len(scene.getTrainCameras())
        pose_opt_type = getattr(opt, 'pose_opt_type', 'sfm')
        if pose_opt_type == 'mlp':
            po = CameraOptModuleMLP(n_cams, cam_scale=scene.cameras_extent).cuda()
        else:
            po = CameraOptModule(n_cams, cam_scale=scene.cameras_extent).cuda()
        po_opt = torch.optim.Adam(po.parameters(), lr=opt.pose_opt_lr, weight_decay=1e-6)
        po_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            po_opt, gamma=0.01 ** (1.0 / opt.iterations))

    train_cams = scene.getTrainCameras()
    _attach_gspl_metric_depths(train_cams, dataset.source_path, gspl_depths)

    # Pre-compute K matrices per camera (intrinsics never change, stored as [1,3,3])
    for cam in train_cams:
        W, H = int(cam.image_width), int(cam.image_height)
        fx = 0.5 * W / math.tan(0.5 * cam.FoVx)
        fy = 0.5 * H / math.tan(0.5 * cam.FoVy)
        cam._K = torch.tensor([[fx,0,W/2.],[0,fy,H/2.],[0,0,1.]],
                              device="cuda", dtype=torch.float32).unsqueeze(0)
    # Pre-allocate gs_params dict (updated in-place each iteration)
    gs_params = {"means": g._xyz, "scales": g._scaling, "quats": g._rotation,
                 "opacities": g._opacity, "sh0": g._features_dc, "shN": g._features_rest}
    strategy.check_sanity(gs_params, gs_opts)

    bar = tqdm(range(1, opt.iterations + 1), desc="Training")
    for it in range(1, opt.iterations + 1):
        # Learning rate schedule for means (matching 3DGS)
        g.opt_means.param_groups[0]['lr'] = g.xyz_scheduler_args(it)
        if it % 1000 == 0: g.oneupSHdegree()

        ci = randint(0, len(train_cams)-1)
        vc = train_cams[ci]
        w2c = vc.world_view_transform.T
        if po is not None:
            vc = copy.copy(vc)  # shallow copy only when we modify camera
            c2w = torch.linalg.inv(w2c)
            c2w_c = po(c2w.unsqueeze(0), torch.tensor([ci], dtype=torch.long, device=w2c.device)).squeeze(0)
            w2c_c = torch.linalg.inv(c2w_c)
            vc.world_view_transform = w2c_c.T
            vc.camera_center = w2c_c.inverse()[3, :3]
            w2c = w2c_c  # use optimized w2c for rendering

        rgb, depth, info = render_gaussians(vc, g)
        gt = vc.original_image.cuda()

        # Update gs_params in-place (dict keys stay same, values refreshed)
        gs_params["means"] = g._xyz
        gs_params["scales"] = g._scaling
        gs_params["quats"] = g._rotation
        gs_params["opacities"] = g._opacity
        gs_params["sh0"] = g._features_dc
        gs_params["shN"] = g._features_rest
        if strategy_type == 'default':
            strategy.step_pre_backward(gs_params, gs_opts, ss, it, info)

        L1 = l1_loss(rgb, gt)
        ssim_v = ssim(rgb, gt)
        loss = 0.8 * L1 + 0.2 * (1.0 - ssim_v)

        if strategy_type == 'mcmc':
            loss = loss + opt.mcmc_opacity_reg * torch.abs(g.get_opacity).mean()
            loss = loss + opt.mcmc_scale_reg * torch.abs(g.get_scaling).mean()

        if depth_l1_weight(it) > 0 and hasattr(vc, 'depth_reliable') and vc.depth_reliable:
            loss += depth_l1_weight(it) * torch.abs(
                (depth - vc.invdepthmap.cuda()) * vc.depth_mask.cuda()).mean()

        loss.backward()

        if strategy_type == 'mcmc':
            strategy.step_post_backward(gs_params, gs_opts, ss, it, info, lr=g.opt_means.param_groups[0]['lr'])
        else:
            strategy.step_post_backward(gs_params, gs_opts, ss, it, info, packed=False)

        # Sync gsplat-modified params back to GaussianModel
        g._xyz = gs_params["means"]
        g._scaling = gs_params["scales"]
        g._rotation = gs_params["quats"]
        g._opacity = gs_params["opacities"]
        g._features_dc = gs_params["sh0"]
        g._features_rest = gs_params["shN"]

        for opt_i in [g.opt_means, g.opt_scales, g.opt_quats, g.opt_opacities,
                       g.opt_sh0, g.opt_shN]:
            opt_i.step()
            opt_i.zero_grad(set_to_none=True)
        if po_opt:
            po_opt.step(); po_opt.zero_grad(set_to_none=True)
            po_scheduler.step()

        # TrimGS: contribution-based pruning (every 1000 iters, 3000-15000)
        if (getattr(opt, 'trim', False) and 3000 < it <= 15000
                and it % 1000 == 0):
            n_trim = trim_contrib_prune(gs_params, gs_opts, prune_ratio=0.1)
            if n_trim > 0:
                # Sync pruned params back to GaussianModel
                g._xyz = gs_params["means"]
                g._scaling = gs_params["scales"]
                g._rotation = gs_params["quats"]
                g._opacity = gs_params["opacities"]
                g._features_dc = gs_params["sh0"]
                g._features_rest = gs_params["shN"]
                print(f"\n[TrimGS] iter {it}: pruned {n_trim:,}, "
                      f"remaining {gs_params['means'].shape[0]:,}")

        if it % 10 == 0:
            bar.set_postfix({"Loss": f"{loss.item():.4f}", "Pts": f"{g._xyz.shape[0]:,}"})
            bar.update(10)

        if it in testing_iters:
            tc = scene.getTestCameras()
            if tc:
                l1t = psnrt = ssit = lpi = 0.0
                for vc2 in tc:
                    r, _, _ = render_gaussians(vc2, g)
                    gt_i = vc2.original_image.cuda()
                    l1t += l1_loss(r, gt_i).item()
                    psnrt += psnr(r, gt_i).mean().item()
                    ssit += ssim(r, gt_i).item()
                    lpi += lpips_fn(r, gt_i).item()
                n = len(tc)
                print(f"\n[ITER {it}] test L1: {l1t/n:.4f}  PSNR: {psnrt/n:.2f}  SSIM: {ssit/n:.4f}  LPIPS: {lpi/n:.4f}  Pts: {g._xyz.shape[0]:,}")
                if po is not None:
                    _eval_poses(po, train_cams, dataset.source_path, it)

        if it in saving_iters:
            print(f"\n[ITER {it}] Saving"); scene.save(it)
            if po is not None:
                _save_optimized_poses(po, train_cams, dataset.model_path, it, dataset.source_path)

    if po is not None:
        _save_optimized_poses(po, train_cams, dataset.model_path, opt.iterations, dataset.source_path)

    _restore_sparse()
    print("Training complete.")


def _eval_poses(po, train_cams, source_path, iteration):
    """Evaluate pose accuracy: Input→GT (baseline), Opt→Input (delta), Opt→GT (final)."""
    import numpy as np
    from utils.read_write_model import read_model, qvec2rotmat

    gt_path = os.path.join(source_path, "sparse", "GT")
    if not os.path.isdir(gt_path):
        gt_path = os.path.join(source_path, "sparse", "1")
    if not os.path.isdir(gt_path):
        print(f"[ITER {iteration}] No GT poses, skip pose eval")
        return

    _, gt_images, _ = read_model(gt_path, ext=".bin")
    gt_dict = {}
    for img in gt_images.values():
        gt_dict[img.name] = (qvec2rotmat(img.qvec), np.asarray(img.tvec, dtype=np.float64))

    # Input poses from sparse/0 (what gspl was initialized with)
    _, input_images, _ = read_model(os.path.join(source_path, "sparse", "0"), ext=".bin")
    input_dict = {}
    for img in input_images.values():
        input_dict[img.name] = (qvec2rotmat(img.qvec), np.asarray(img.tvec, dtype=np.float64))

    # Optimized poses from CameraOptModule
    opt_dict = {}
    with torch.no_grad():
        for ci, cam in enumerate(train_cams):
            w2c = cam.world_view_transform.T
            c2w = torch.linalg.inv(w2c)
            c2w_opt = po(c2w.unsqueeze(0), torch.tensor([ci], dtype=torch.long, device=w2c.device)).squeeze(0)
            w2c_opt = torch.linalg.inv(c2w_opt)
            opt_dict[cam.image_name] = (w2c_opt[:3, :3].cpu().numpy(),
                                         w2c_opt[:3, 3].cpu().numpy())

    common = sorted(set(gt_dict) & set(input_dict) & set(opt_dict))
    if len(common) < 3:
        print(f"[ITER {iteration}] Too few matched poses ({len(common)}), skip")
        return

    def camera_center(R, t):
        return -(R.T @ t)

    def dict_to_se3(d, names):
        se3 = np.zeros((len(names), 4, 4)); se3[:, 3, 3] = 1
        centers = np.zeros((len(names), 3))
        for i, n in enumerate(names):
            R, t = d[n]
            se3[i, :3, :3] = R; se3[i, :3, 3] = t
            centers[i] = camera_center(R, t)
        return se3, centers

    input_se3, c_input = dict_to_se3(input_dict, common)
    opt_se3, c_opt = dict_to_se3(opt_dict, common)
    gt_se3, c_gt = dict_to_se3(gt_dict, common)

    def compute_metrics(pred_se3, c_pred, ref_se3, c_ref, label):
        """Align pred→ref via Umeyama on camera centers, then compute ATE/RRE/RTE."""
        N = len(c_pred)
        mu_p = c_pred.mean(0); mu_r = c_ref.mean(0)
        pc = c_pred - mu_p; rc = c_ref - mu_r
        cov = rc.T @ pc / N
        u, s_vals, vh = np.linalg.svd(cov)
        d = np.eye(3)
        if np.linalg.det(u) * np.linalg.det(vh) < 0: d[-1, -1] = -1
        R_a = u @ d @ vh
        sc = np.trace(np.diag(s_vals) @ d) / np.mean(np.sum(pc**2, axis=1))
        t_a = mu_r - sc * (R_a @ mu_p)

        # ATE
        c_aligned = (sc * (R_a @ c_pred.T)).T + t_a
        ate = np.sqrt(np.mean(np.linalg.norm(c_aligned - c_ref, axis=1)**2))

        # Align SE3
        pred_a = np.zeros_like(pred_se3); pred_a[:, 3, 3] = 1
        for i in range(N):
            Ri, ti = pred_se3[i, :3, :3], pred_se3[i, :3, 3]
            ci = camera_center(Ri, ti)
            cia = sc * (R_a @ ci) + t_a.flatten()
            Ria = Ri @ R_a.T
            pred_a[i, :3, :3] = Ria
            pred_a[i, :3, 3] = -Ria @ cia

        dev = torch.device("cuda")
        pt = torch.tensor(pred_a, dtype=torch.float32, device=dev)
        rt = torch.tensor(ref_se3, dtype=torch.float32, device=dev)
        i1, i2 = torch.combinations(torch.arange(N), 2).unbind(-1)
        pr = torch.linalg.inv(pt[i1]) @ pt[i2]
        rr = torch.linalg.inv(rt[i1]) @ rt[i2]
        rre = torch.rad2deg(torch.arccos(
            torch.clamp((torch.diagonal(pr[:, :3, :3] @ rr[:, :3, :3].transpose(-2, -1),
                                        dim1=-2, dim2=-1).sum(-1) - 1) / 2, -1.0, 1.0))).cpu().numpy()
        rte = torch.rad2deg(torch.arccos(
            torch.clamp(torch.sum(pr[:, :3, 3] * rr[:, :3, 3], dim=-1) /
                        (torch.norm(pr[:, :3, 3], dim=-1) * torch.norm(rr[:, :3, 3], dim=-1)), -1.0, 1.0))).cpu().numpy()

        def recall(err, th):
            return (err < th).mean() * 100

        print(f"  {label:12s}  ATE: {ate:.4f}m | "
              f"RRE: {rre.mean():.2f}°/{np.median(rre):.2f}° | "
              f"RTE: {rte.mean():.2f}°/{np.median(rte):.2f}° | "
              f"RRA@5: {recall(rre,5):.1f}%")
        return ate, rre, rte

    print(f"\n[ITER {iteration}] Pose Eval ({len(common)} pairs):")

    # 1. Input (BA) vs GT — baseline: how good are BA-optimized poses?
    compute_metrics(input_se3, c_input, gt_se3, c_gt, "Input→GT")
    # 2. Opt vs Input — how much did CameraOptModule change?
    compute_metrics(opt_se3, c_opt, input_se3, c_input, "Opt→Input")
    # 3. Opt vs GT — final accuracy after pose optimization
    compute_metrics(opt_se3, c_opt, gt_se3, c_gt, "Opt→GT")


def _save_optimized_poses(po, train_cams, model_path, iteration, source_path):
    """Save optimized poses as COLMAP sparse model (images.bin, cameras.bin, points3D.bin)."""
    from utils.read_write_model import read_model, write_model, rotmat2qvec

    sparse_dir = os.path.join(source_path, "sparse", "0")
    if not os.path.isdir(sparse_dir):
        print(f"[ITER {iteration}] No COLMAP model at {sparse_dir}, skip pose save")
        return

    cameras, images, points3D = read_model(sparse_dir, ext=".bin")

    with torch.no_grad():
        for ci, cam in enumerate(train_cams):
            w2c = cam.world_view_transform.T
            c2w = torch.linalg.inv(w2c)
            c2w_opt = po(c2w.unsqueeze(0), torch.tensor([ci], dtype=torch.long, device=w2c.device)).squeeze(0)
            w2c_opt = torch.linalg.inv(c2w_opt)
            R = w2c_opt[:3, :3].cpu().numpy()
            t = w2c_opt[:3, 3].cpu().numpy()
            qvec = rotmat2qvec(R)
            # Image namedtuple is immutable; replace with new one
            for img_id, img in list(images.items()):
                if img.name == cam.image_name:
                    images[img_id] = img._replace(qvec=qvec, tvec=t)
                    break

    out_dir = os.path.join(model_path, "sparse", str(iteration))
    os.makedirs(out_dir, exist_ok=True)
    write_model(cameras, images, points3D, out_dir, ext=".bin")
    print(f"[ITER {iteration}] Optimized COLMAP saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    lp = ModelParams(parser); op = OptimizationParams(parser)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000,30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7000,30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--colmap-subdir", default="0",
                        help="COLMAP sparse subdirectory (default: 0; use 1 for VGGT-only input)")
    parser.add_argument("--pose-opt", action="store_true")
    parser.add_argument("--trim", action="store_true", help="Enable TrimGS contribution pruning")
    parser.add_argument("--pose-opt-lr", type=float, default=1e-5,
                        help="Pose optimizer learning rate (default: 1e-5)")
    parser.add_argument("--pose-opt-type", choices=["sfm", "mlp"], default="sfm",
                        help="Pose optimization mode: sfm (per-cam 9D) or mlp (shared MLP)")
    parser.add_argument("--strategy", choices=["default", "mcmc"], default="default",
                        help="GS densification strategy (default: default)")
    parser.add_argument("--mcmc-cap-max", type=int, default=5_000_000)
    parser.add_argument("--mcmc-growth-factor", type=float, default=1.05,
                        help="MCMC growth factor per refine step (default: 1.05 = 5%%)")
    parser.add_argument("--mcmc-noise-lr", type=float, default=5e5)
    parser.add_argument("--mcmc-refine-every", type=int, default=100)
    parser.add_argument("--mcmc-opacity-reg", type=float, default=0.01,
                        help="MCMC opacity regularization weight (CityGaussian default: 0.01)")
    parser.add_argument("--mcmc-scale-reg", type=float, default=0.01,
                        help="MCMC scale regularization weight (CityGaussian default: 0.01)")
    args = parser.parse_args()
    safe_state(args.quiet)
    opt = op.extract(args)
    opt.pose_opt = args.pose_opt
    opt.trim = args.trim
    opt.pose_opt_lr = args.pose_opt_lr
    opt.pose_opt_type = args.pose_opt_type
    opt.strategy = args.strategy
    opt.mcmc_cap_max = args.mcmc_cap_max
    opt.mcmc_growth_factor = args.mcmc_growth_factor
    opt.mcmc_noise_lr = args.mcmc_noise_lr
    opt.mcmc_refine_every = args.mcmc_refine_every
    opt.mcmc_opacity_reg = args.mcmc_opacity_reg
    opt.mcmc_scale_reg = args.mcmc_scale_reg
    opt.colmap_subdir = args.colmap_subdir
    training(lp.extract(args), opt, args.test_iterations, args.save_iterations)


if __name__ == "__main__":
    main()
