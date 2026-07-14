#!/usr/bin/env python3
"""
VGGT inference → COLMAP + depth maps in one shot (no intermediate .npz).
"""
import argparse
import os
import sys

import numpy as np
import torch

# Ensure local vggt_omega package is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera

from export_colmap import predictions_to_colmap, export_depth_maps, scan_image_dir, get_image_size


def run_vggt_pipeline(image_dir, checkpoint, output_sparse0, output_sparse1,
                      output_depth, vggt_res=624, target_res=1600,
                      conf_thres=3.0, stride=8):
    """Run VGGT inference and export everything in one pass (no .npz saved)."""
    image_paths = scan_image_dir(image_dir)
    width, height = get_image_size(image_paths[0])
    N = len(image_paths)
    print(f"Found {N} images, original size {width}x{height}")

    # Load model
    print(f"Loading checkpoint: {checkpoint}")
    model = VGGTOmega().to("cuda").eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))

    # Preprocess images
    images = load_and_preprocess_images(
        image_paths, image_resolution=vggt_res,
        mode="max_size", patch_size=16
    ).to("cuda")
    Hd, Wd = images.shape[2:4]
    print(f"Inference on {N} images ({N}×3×{Hd}×{Wd})")

    # Run inference
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        predictions = model(images)

    # Decode poses
    extrinsics, intrinsics = encoding_to_camera(
        predictions["pose_enc"],
        predictions["images"].shape[-2:],
    )
    ext_np = extrinsics.cpu().numpy()
    int_np = intrinsics.cpu().numpy()
    depth_np = predictions["depth"].cpu().numpy()
    conf_np = predictions["depth_conf"].cpu().numpy()
    image_names = np.array([os.path.basename(p) for p in image_paths])

    # Save predictions.npz (needed by BA for raw depth + poses)
    # output_sparse0 is <scene>/sparse/0, so go up 2 levels to get <scene>
    scene_dir = os.path.dirname(os.path.dirname(output_sparse0))
    npz_path = os.path.join(scene_dir, "predictions.npz")
    np.savez(npz_path,
             depth=depth_np, depth_conf=conf_np,
             extrinsics=ext_np, intrinsics=int_np,
             image_names=image_names)
    print(f"Saved predictions.npz → {npz_path}")

    # Build a dict for in-memory export functions
    data = {
        "extrinsics": ext_np,
        "intrinsics": int_np,
        "depth": depth_np,
        "depth_conf": conf_np,
        "image_names": image_names,
    }

    # Export COLMAP
    print(f"Exporting COLMAP to {output_sparse0} ...")
    os.makedirs(output_sparse0, exist_ok=True)
    predictions_to_colmap(data, image_paths, output_sparse0,
                          width, height, conf_thres=conf_thres, stride=stride)

    # Copy to sparse/1 (VGGT reference, not GT)
    if output_sparse1:
        import shutil
        os.makedirs(output_sparse1, exist_ok=True)
        for fname in ["cameras.bin", "images.bin", "points3D.bin"]:
            src = os.path.join(output_sparse0, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(output_sparse1, fname))
        print(f"Copied VGGT reference to {output_sparse1}/")

    # Export depth + confidence maps
    if output_depth:
        os.makedirs(output_depth, exist_ok=True)
        export_depth_maps(data, image_paths, output_depth, target_max_res=target_res)

    # Free GPU memory
    del model, images, predictions
    torch.cuda.empty_cache()

    print("Done.")


def main():
    parser = argparse.ArgumentParser(
        description="VGGT inference + COLMAP export + depth export (no intermediate .npz)"
    )
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path (.pt)")
    parser.add_argument("--image-dir", required=True, help="Directory containing images")
    parser.add_argument("--image-resolution", type=int, default=624,
                        help="VGGT image resolution (default: 624)")
    parser.add_argument("--target-res", type=int, default=1600,
                        help="Target max resolution for depth maps (default: 1600)")
    parser.add_argument("--output-sparse0", required=True,
                        help="Output directory for COLMAP (sparse/0)")
    parser.add_argument("--output-sparse1", default=None,
                        help="Output directory for VGGT reference (sparse/1)")
    parser.add_argument("--output-depth", default=None,
                        help="Output directory for depth+confidence maps")
    parser.add_argument("--conf-thres", type=float, default=3.0,
                        help="Depth confidence threshold for COLMAP points (default: 3.0)")
    parser.add_argument("--stride", type=int, default=8,
                        help="Point cloud subsampling stride (default: 8)")
    args = parser.parse_args()

    run_vggt_pipeline(
        image_dir=args.image_dir,
        checkpoint=args.checkpoint,
        output_sparse0=args.output_sparse0,
        output_sparse1=args.output_sparse1,
        output_depth=args.output_depth,
        vggt_res=args.image_resolution,
        target_res=args.target_res,
        conf_thres=args.conf_thres,
        stride=args.stride,
    )


if __name__ == "__main__":
    main()
