"""gsplat renderer helpers."""
import math, torch
from gsplat import rasterization


def build_camera(cam_info, resolution=-1):
    """Build a 4x4 world-to-camera matrix and compute intrinsics from cam_info."""
    R = torch.tensor(cam_info.R, dtype=torch.float32, device="cuda")
    T = torch.tensor(cam_info.T, dtype=torch.float32, device="cuda")
    w2c = torch.eye(4, device="cuda")
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -R.T @ T
    return w2c


def render_gaussians(w2c, gaussians):
    """Render Gaussians via gsplat with given 4x4 w2c matrix."""
    H, W = gaussians.image_height, gaussians.image_width
    fx = 0.5 * W / math.tan(0.5 * gaussians.FoVx)
    fy = 0.5 * H / math.tan(0.5 * gaussians.FoVy)
    K = torch.tensor([[fx,0,W/2.],[0,fy,H/2.],[0,0,1.]], device=w2c.device).unsqueeze(0)

    m = gaussians._xyz
    q = gaussians.get_rotation
    s = gaussians.get_scaling
    o = gaussians.get_opacity.squeeze(-1)
    f = gaussians.get_features

    colors, _, info = rasterization(
        means=m, quats=q, scales=s, opacities=o, colors=f,
        viewmats=w2c.unsqueeze(0), Ks=K, width=W, height=H,
        sh_degree=gaussians.active_sh_degree, render_mode="RGB")

    _, d_out, _ = rasterization(
        means=m, quats=q, scales=s, opacities=o, colors=f,
        viewmats=w2c.unsqueeze(0), Ks=K, width=W, height=H,
        sh_degree=0, render_mode="D")

    rgb = colors[0].permute(2,0,1)
    depth = d_out[0].squeeze(-1).unsqueeze(0)
    info["width"] = W; info["height"] = H; info["n_cameras"] = 1
    return rgb, depth, info
