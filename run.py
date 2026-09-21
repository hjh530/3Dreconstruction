#!/usr/bin/env python3
"""
run.py — End-to-end 3D reconstruction pipeline: multi-view images → mesh.

Usage:
    python run.py <scene_name> [--skip-vggt] [--skip-ba] [--skip-reconstruction] [--mesh]

Examples:
    # Full pipeline
    python run.py bike --eval --mesh

    # Skip VGGT (already have sparse + depth)
    python run.py bike --skip-vggt

    # VGGT + BA only (no reconstruction training)
    python run.py bike --skip-reconstruction --eval
"""
import argparse
import datetime
import os
import subprocess
import sys


def run_stage(name, cmd, check=True, cwd=None):
    print("=" * 60)
    print(f"  {name}")
    print("=" * 60)
    print(f"  $ {' '.join(cmd)}")
    sys.stdout.flush()

    env = os.environ.copy()
    torch_lib = os.path.join(
        os.path.dirname(os.path.dirname(sys.executable)),
        "lib", "python3.11", "site-packages", "torch", "lib"
    )
    if "LD_LIBRARY_PATH" in env:
        env["LD_LIBRARY_PATH"] = torch_lib + ":" + env["LD_LIBRARY_PATH"]
    else:
        env["LD_LIBRARY_PATH"] = torch_lib

    result = subprocess.run(cmd, env=env, cwd=cwd)
    if check and result.returncode != 0:
        print(f"\n[ERROR] Stage failed: {name}")
        sys.exit(result.returncode)
    print()
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(
        description="VGGT-to-Mesh: End-to-end 3D reconstruction pipeline"
    )
    parser.add_argument("scene", help="Scene name (subfolder in input/)")
    # Skip flags
    parser.add_argument("--skip-vggt", action="store_true",
                        help="Skip VGGT stage (if COLMAP + depth already exists)")
    parser.add_argument("--skip-ba", action="store_true",
                        help="Skip Bundle Adjustment")
    parser.add_argument("--skip-3dgs", "--skip-reconstruction", dest="skip_3dgs",
                        action="store_true", help="Skip reconstruction training")
    # Model
    parser.add_argument("--model", choices=["pgsr", "3dgs", "2dgs", "gspl"], default="pgsr",
                        help="Reconstruction backend: pgsr (default), 3dgs, 2dgs, or gspl")
    parser.add_argument("--pose-opt-type", choices=["sfm", "mlp"], default="sfm",
                        help="Pose opt mode for gspl: sfm (per-cam) or mlp (shared MLP)")
    parser.add_argument("--pose-opt-lr", type=float, default=1e-5,
                        help="Pose opt learning rate (default: 1e-5)")
    parser.add_argument("--colmap-subdir", default="0",
                        help="COLMAP sparse subdirectory for PGSR/gspl (default: 0; use 1 for VGGT-only)")
    # Mesh
    parser.add_argument("--mesh", action="store_true",
                        help="Generate mesh after training")
    parser.add_argument("--unbounded", action="store_true",
                        help="Use unbounded mesh extraction (for outdoor/large scenes)")
    parser.add_argument("--mesh-res", type=int, default=1024,
                        help="Marching cubes resolution for unbounded mesh (default: 1024)")
    # VGGT params
    parser.add_argument("--vggt-res", type=int, default=624,
                        help="VGGT image resolution, longest edge (default: 624)")
    # BA params
    parser.add_argument("--sp-res", type=int, default=1600,
                        help="SuperPoint resolution for BA (default: 1600)")
    parser.add_argument("--tau", type=float, default=1.0,
                        help="Angular filter threshold in degrees (default: 1.0)")
    parser.add_argument("--nn-frames", type=int, default=20,
                        help="NN frames per image for sequential matching (default: 20)")
    parser.add_argument("--sparse", action="store_true",
                        help="Use sparse BA only (default: dense point cloud)")
    parser.add_argument("--dense-stride", type=int, default=4,
                        help="Dense pixel stride (default: 4)")
    parser.add_argument("--dense-conf", type=float, default=0.0,
                        help="Dense confidence threshold (0=median of VGGT conf)")
    parser.add_argument("--dense-ratio", type=float, default=0.2,
                        help="Fraction of stable frames for dense (default: 0.2)")
    parser.add_argument("--max-iter", type=int, default=150,
                        help="BA max iterations (default: 150)")
    # Reconstruction params
    parser.add_argument("--trim", action="store_true",
                        help="Enable TrimGS contribution-based pruning during training")
    parser.add_argument("--strategy", choices=["default", "mcmc"], default="default",
                        help="GS densification strategy for gspl model (default: default)")
    parser.add_argument("--mcmc-cap", type=int, default=5_000_000,
                        help="MCMC max GS count (default: 5000000)")
    parser.add_argument("--mcmc-growth", type=float, default=1.05,
                        help="MCMC growth factor per step (default: 1.05 = 5%%)")
    parser.add_argument("--mcmc-noise-lr", type=float, default=5e5,
                        help="MCMC position noise scale (CityGaussian pose config often uses 5e4)")
    parser.add_argument("--mcmc-opacity-reg", type=float, default=0.01,
                        help="MCMC opacity regularization weight (default: 0.01)")
    parser.add_argument("--mcmc-scale-reg", type=float, default=0.01,
                        help="MCMC scale regularization weight (default: 0.01)")
    parser.add_argument("--gs-iter", type=int, default=30000,
                        help="Reconstruction training iterations (default: 30000)")
    parser.add_argument("--pgsr-max-depth", type=float, default=5.0,
                        help="PGSR TSDF depth truncation (default: 5.0)")
    parser.add_argument("--pgsr-voxel-size", type=float, default=0.002,
                        help="PGSR TSDF voxel size (default: 0.002)")
    parser.add_argument("--pgsr-use-depth-filter", action="store_true",
                        help="Enable PGSR depth filtering during mesh extraction")
    parser.add_argument("--optimizer-type", default="sparse_adam",
                        choices=["default", "sparse_adam"],
                        help="3DGS optimizer (default: sparse_adam)")
    # Eval
    parser.add_argument("--eval", action="store_true",
                        help="Run evaluation (ATE/RRE/RTE metrics)")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    scene_dir = os.path.join(project_root, "input", args.scene)
    checkpoint = os.path.join(project_root, "VGGT", "checkpoints",
                              "vggt_omega_1b_512.pt")
    python = sys.executable

    # Validate input
    img_dir = os.path.join(scene_dir, "images")
    if not os.path.isdir(img_dir):
        if os.path.isdir(scene_dir) and os.listdir(scene_dir):
            img_dir = scene_dir
        else:
            print(f"ERROR: Scene directory not found: {scene_dir}")
            sys.exit(1)

    # Short unique run ID (timestamp + scene)
    run_id = datetime.datetime.now().strftime("%m%d-%H%M") + "-" + os.urandom(2).hex()
    out_dir = os.path.join(project_root, "output", args.scene, run_id)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output directory: {out_dir}")

    # ── Stage 1+2: VGGT Inference → COLMAP + Depth ─────────────────────
    if not args.skip_vggt:
        os.makedirs(os.path.join(scene_dir, "sparse", "0"), exist_ok=True)
        os.makedirs(os.path.join(scene_dir, "sparse", "1"), exist_ok=True)
        os.makedirs(os.path.join(scene_dir, "depthimages"), exist_ok=True)

        run_stage(
            "Stage 1/7: VGGT → COLMAP + Depth",
            [python, os.path.join(project_root, "VGGT", "run.py"),
             "--checkpoint", checkpoint,
             "--image-dir", img_dir,
             "--image-resolution", str(args.vggt_res),
             "--target-res", str(args.sp_res),
             "--output-sparse0", os.path.join(scene_dir, "sparse", "0"),
             "--output-sparse1", os.path.join(scene_dir, "sparse", "1"),
             "--output-depth", os.path.join(scene_dir, "depthimages")],
        )
    else:
        print("=" * 60)
        print("  Stage 1+2: Skipped (--skip-vggt)")
        print("=" * 60)

    # ── Stage 3: Bundle Adjustment ──────────────────────────────────────
    if not args.skip_ba:
        ba_cmd = [
            python, os.path.join(project_root, "BA", "run_ba.py"),
            "--scene", scene_dir,
            "--sp_res", str(args.sp_res),
            "--tau", str(args.tau),
            "--nn_frames", str(args.nn_frames),
            "--max_iter", str(args.max_iter),
        ]
        if not args.sparse:
            ba_cmd.append("--dense")
            ba_cmd.extend(["--dense_stride", str(args.dense_stride)])
            ba_cmd.extend(["--dense_conf", str(args.dense_conf)])
            ba_cmd.extend(["--dense_ratio", str(args.dense_ratio)])
        run_stage("Stage 3/7: Bundle Adjustment" + (" (dense)" if not args.sparse else " (sparse)"), ba_cmd)

    else:
        print("=" * 60)
        print("  Stage 3: Skipped (--skip-ba)")
        print("=" * 60)

    # ── Stage 4: Evaluation ──────────────────────────────────────────────
    if args.eval:
        run_stage(
            "Stage 4/7: Evaluation",
            [python, os.path.join(project_root, "BA", "evaluate.py"),
             args.scene, "sparse"],
        )

    # ── Stage 5: Depth Params ────────────────────────────────────────────
    params_path = os.path.join(scene_dir, "sparse", "0", "depth_params.json")
    if os.path.exists(params_path):
        print("=" * 60)
        print(f"  Stage 5/7: Depth Params ✓ ({params_path})")
        print("=" * 60)
    else:
        print("  ⚠ depth_params.json not found (BA may have been skipped)")

    # ── Stage 6: GS Training ─────────────────────────────────────────────
    if not args.skip_3dgs:
        if args.model == "2dgs":
            gs_cmd = [
                python, os.path.join(project_root, "2d-gaussian-splatting", "train.py"),
                "-s", scene_dir,
                "-m", out_dir,
                "--eval",
            ]
            if args.trim:
                gs_cmd.append("--trim")
            run_stage("Stage 6/7: 2DGS Training" + (" (+trim)" if args.trim else ""), gs_cmd)
        elif args.model == "gspl":
            gs_cmd = [
                python, os.path.join(project_root, "gspl", "train.py"),
                "-s", scene_dir,
                "-m", out_dir,
                "--depths", "depthimages",
                "--iterations", str(args.gs_iter),
                "--optimizer_type", args.optimizer_type,
                "--white_background",
                "--data_device", "cpu",
                "--eval",
                "--pose-opt",
                "--pose-opt-type", args.pose_opt_type,
                "--pose-opt-lr", str(args.pose_opt_lr),
                "--colmap-subdir", args.colmap_subdir,
                "--strategy", args.strategy,
                "--mcmc-cap-max", str(args.mcmc_cap),
                "--mcmc-growth-factor", str(args.mcmc_growth),
                "--mcmc-noise-lr", str(args.mcmc_noise_lr),
                "--mcmc-opacity-reg", str(args.mcmc_opacity_reg),
                "--mcmc-scale-reg", str(args.mcmc_scale_reg),
            ]
            if args.trim:
                gs_cmd.append("--trim")
            run_stage("Stage 6/7: gspl Training (+pose-opt)" + (" (+trim)" if args.trim else ""), gs_cmd)
        elif args.model == "pgsr":
            pgsr_root = os.path.join(project_root, "pgsr")
            gs_cmd = [
                python, os.path.join(pgsr_root, "train.py"),
                "-s", scene_dir,
                "-m", out_dir,
                "--iterations", str(args.gs_iter),
                "--test_iterations", str(args.gs_iter),
                "--save_iterations", str(args.gs_iter),
                "--sparse_subdir", args.colmap_subdir,
                "--white_background",
                "--eval",
            ]
            run_stage("Stage 6/7: PGSR Training", gs_cmd, cwd=pgsr_root)
        else:
            gs_cmd = [
                python, os.path.join(project_root, "gaussian-splatting", "train.py"),
                "-s", scene_dir,
                "-m", out_dir,
                "--depths", "depthimages",
                "--iterations", str(args.gs_iter),
                "--optimizer_type", args.optimizer_type,
                "--white_background",
                "--data_device", "cpu",
                "--eval",
            ]
            if args.trim:
                gs_cmd.append("--trim")
            run_stage("Stage 6/7: 3DGS Training" + (" (+trim)" if args.trim else ""), gs_cmd)

    # ── Stage 7: Mesh Generation ─────────────────────────────────────────
    if args.mesh and args.model in ("2dgs", "pgsr"):
        if args.model == "pgsr":
            pgsr_root = os.path.join(project_root, "pgsr")
            mesh_cmd = [
                python, os.path.join(pgsr_root, "render.py"),
                "-m", out_dir,
                "--sparse_subdir", args.colmap_subdir,
                "--skip_test",
                "--max_depth", str(args.pgsr_max_depth),
                "--voxel_size", str(args.pgsr_voxel_size),
            ]
            if args.pgsr_use_depth_filter:
                mesh_cmd.append("--use_depth_filter")
            run_stage("Stage 7/7: PGSR Render + Mesh", mesh_cmd, cwd=pgsr_root)
        else:
            mesh_cmd = [
                python, os.path.join(project_root, "2d-gaussian-splatting", "render.py"),
                "-m", out_dir,
                "--skip_train",
                "--skip_test",
            ]
            if args.unbounded:
                mesh_cmd.append("--unbounded")
            run_stage("Stage 7/7: Mesh", mesh_cmd)

    print("=" * 60)
    print(f"  Pipeline complete!")
    print(f"  Output: {out_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
