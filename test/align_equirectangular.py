"""
Align two equirectangular (360°) images using Robust 360-8PA.

This script takes two equirectangular images, extracts and matches features
between them, estimates the relative camera pose using the Robust 360-8PA
method, and optionally warps the second image to align with the first.

Usage:
    python test/align_equirectangular.py --img1 path/to/image1.png --img2 path/to/image2.png [--output path/to/output.png]

The script outputs:
    - Estimated rotation (Euler angles in degrees)
    - Estimated translation direction
    - Number of inlier feature matches
    - Aligned (warped) image saved to disk
"""

import argparse
import sys
import os
import cv2
import numpy as np

from utils.camera_models.sphere import Sphere
from utils.geometry_utilities import evaluate_error_in_transformation
from solvers import (
    get_cam_pose_by_ransac_GSM_const_wSK,
    get_cam_pose_by_ransac_8pa,
    get_cam_pose_by_8pa,
    get_cam_pose_by_opt_SK,
    get_cam_pose_by_GSM_const_wSK,
    RANSAC_8PA,
    G8PA,
)
from config import Cfg


def extract_and_match_features(img1, img2, max_corners=1000, quality=0.001,
                                min_distance=10, block_size=7, levels=3):
    """
    Extract Shi-Tomasi features from img1 and track them to img2 using LKT optical flow.
    
    Returns:
        matches_1: pixel coordinates in img1, shape (N, 2)
        matches_2: pixel coordinates in img2, shape (N, 2)
    """
    if len(img1.shape) > 2:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    else:
        gray1 = img1
    if len(img2.shape) > 2:
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    else:
        gray2 = img2

    # Shi-Tomasi corner detection
    feature_params = dict(
        maxCorners=max_corners,
        qualityLevel=quality,
        minDistance=min_distance,
        blockSize=block_size
    )
    corners = cv2.goodFeaturesToTrack(gray1, mask=None, **feature_params)

    if corners is None or len(corners) < 8:
        raise RuntimeError(f"Only found {0 if corners is None else len(corners)} features. "
                          f"Need at least 8 for the 8-point algorithm.")

    # LKT optical flow tracking
    lk_params = dict(
        winSize=(block_size * 2 + 1, block_size * 2 + 1),
        maxLevel=levels,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.001)
    )

    pts1 = corners.reshape(-1, 1, 2)
    pts2, status, err = cv2.calcOpticalFlowPyrLK(gray1, gray2, pts1, None, **lk_params)

    # Back-track for validation
    pts1_back, status_back, _ = cv2.calcOpticalFlowPyrLK(gray2, gray1, pts2, None, **lk_params)

    # Filter by forward-backward consistency
    d = abs(pts1 - pts1_back).reshape(-1, 2).max(-1)
    good = (status.flatten() == 1) & (status_back.flatten() == 1) & (d < 1.0)

    matches_1 = pts1.reshape(-1, 2)[good]
    matches_2 = pts2.reshape(-1, 2)[good]

    return matches_1, matches_2


def pixels_to_bearings(pixels, cam):
    """
    Convert pixel coordinates (N, 2) to bearing vectors (3, N) on the unit sphere.
    """
    # pixel2euclidean_space expects (N, 2) and returns (3, N)
    bearings = cam.pixel2euclidean_space(pixels)
    return bearings


def estimate_relative_pose(bearings_1, bearings_2, method='ransac_robust',
                           residual_threshold=0.01, probability_success=0.99,
                           expected_inliers=0.5):
    """
    Estimate relative camera pose from bearing vector correspondences.
    
    Args:
        bearings_1: (3, N) bearing vectors from image 1
        bearings_2: (3, N) bearing vectors from image 2
        method: one of 'robust', 'ransac_robust', '8pa', 'ransac_8pa'
        
    Returns:
        cam_pose: (4, 4) relative transformation matrix
        n_inliers: number of RANSAC inliers (0 if no RANSAC)
    """
    if method in ('ransac_robust', 'ransac_8pa'):
        # Create a minimal config for RANSAC
        import yaml
        config_data = {
            'residual_threshold': residual_threshold,
            'probability_success': probability_success,
            'expected_inliers': expected_inliers,
            'dataset_name': 'MP3D_VO',
            'scene': 'alignment',
            'scene_version': '0',
            'initial_frame': 0,
            'skipped_frames': 1,
        }
        tmp_yaml = '/tmp/_align_config.yaml'
        with open(tmp_yaml, 'w') as f:
            yaml.dump(config_data, f)
        cfg = Cfg.from_cfg_file(tmp_yaml)
        os.remove(tmp_yaml)

        if method == 'ransac_robust':
            cam_pose = get_cam_pose_by_ransac_GSM_const_wSK(
                x1=bearings_1, x2=bearings_2, cfg=cfg)
        else:
            cam_pose = get_cam_pose_by_ransac_8pa(
                x1=bearings_1, x2=bearings_2, cfg=cfg)
        # Count inliers using the solver
        g8p = G8PA()
        e = g8p.get_e_from_cam_pose(cam_pose)
        residuals = g8p.projected_error(e=e, x1=bearings_1, x2=bearings_2)
        n_inliers = int(np.sum(np.abs(residuals) < residual_threshold))
    else:
        if method == 'robust':
            cam_pose = get_cam_pose_by_GSM_const_wSK(x1=bearings_1, x2=bearings_2)
        else:
            cam_pose = get_cam_pose_by_8pa(x1=bearings_1, x2=bearings_2)
        n_inliers = bearings_1.shape[1]

    return cam_pose, n_inliers


def rotation_matrix_to_euler(R):
    """Convert rotation matrix to Euler angles (roll, pitch, yaw) in degrees."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0
    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)


def warp_equirectangular(img2, cam_pose, shape):
    """
    Warp img2 to align with img1's viewpoint using the estimated rotation.
    Uses the Sphere camera model's bearing vectors for reprojection.
    
    Args:
        img2: the second equirectangular image
        cam_pose: (4, 4) relative camera pose from img1 to img2
        shape: (height, width) of the equirectangular images
        
    Returns:
        warped_img: warped version of img2
    """
    cam = Sphere(shape=shape)
    # default_bearings is (3, H*W) — the bearing vectors for every pixel
    bearings = cam.default_bearings  # (3, H*W)

    # Apply the INVERSE rotation to warp img2 into img1's frame
    R = cam_pose[:3, :3]
    # Rotate bearing vectors: for each bearing b in img1, find where it maps in img2
    rotated_bearings = R @ bearings  # (3, H*W)

    # Convert rotated bearings back to spherical coordinates, then to pixel coordinates
    # theta = arctan2(x, z), phi = arcsin(-y)
    x, y, z = rotated_bearings[0], rotated_bearings[1], rotated_bearings[2]
    theta = np.arctan2(x, z)
    phi = np.arcsin(np.clip(-y, -1, 1))

    # Convert (theta, phi) to pixel coordinates using K matrix
    h, w = shape
    u = (theta + np.pi) / (2 * np.pi) * w - 0.5
    v = (np.pi / 2 - phi) / np.pi * h - 0.5

    # Bilinear interpolation
    u = u.astype(np.float32).reshape(h, w)
    v = v.astype(np.float32).reshape(h, w)

    # cv2.remap does bilinear interpolation by default
    if len(img2.shape) > 2:
        warped = cv2.remap(img2, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    else:
        warped = cv2.remap(img2, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    return warped


def draw_matches_on_equirectangular(img1, img2, matches_1, matches_2, max_draw=200):
    """Create a side-by-side visualization with feature matches drawn."""
    h, w = img1.shape[:2]
    vis = np.hstack([img1, img2])
    
    # Draw a subset of matches
    n = min(len(matches_1), max_draw)
    indices = np.random.choice(len(matches_1), n, replace=False) if len(matches_1) > n else range(n)
    
    for i in indices:
        pt1 = tuple(matches_1[i].astype(int))
        pt2 = (int(matches_2[i][0] + w), int(matches_2[i][1]))
        color = tuple(np.random.randint(0, 255, 3).tolist())
        cv2.circle(vis, pt1, 3, color, -1)
        cv2.circle(vis, pt2, 3, color, -1)
        cv2.line(vis, pt1, pt2, color, 1)
    
    return vis


def main():
    parser = argparse.ArgumentParser(
        description='Align two equirectangular images using Robust 360-8PA')
    parser.add_argument('--img1', required=True, help='Path to first equirectangular image')
    parser.add_argument('--img2', required=True, help='Path to second equirectangular image')
    parser.add_argument('--output', default=None, help='Path to save warped output image')
    parser.add_argument('--matches-vis', default=None, help='Path to save feature matches visualization')
    parser.add_argument('--method', default='ransac_robust',
                       choices=['robust', 'ransac_robust', '8pa', 'ransac_8pa'],
                       help='Pose estimation method (default: ransac_robust)')
    parser.add_argument('--max-features', type=int, default=1000,
                       help='Maximum number of features to extract')
    parser.add_argument('--residual-threshold', type=float, default=0.01,
                       help='RANSAC residual threshold')
    parser.add_argument('--expected-inliers', type=float, default=0.5,
                       help='Expected inlier ratio for RANSAC')
    args = parser.parse_args()

    # Load images
    print(f"Loading images...")
    img1 = cv2.imread(args.img1)
    img2 = cv2.imread(args.img2)
    if img1 is None:
        print(f"Error: Could not load image: {args.img1}")
        sys.exit(1)
    if img2 is None:
        print(f"Error: Could not load image: {args.img2}")
        sys.exit(1)

    # Resize img2 to match img1 if needed
    if img1.shape[:2] != img2.shape[:2]:
        print(f"Warning: Image sizes differ. Resizing img2 from {img2.shape[:2]} to {img1.shape[:2]}")
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    h, w = img1.shape[:2]
    shape = (h, w)
    print(f"Image size: {w}x{h}")

    # Step 1: Extract and match features
    print(f"\n[Step 1] Extracting and matching features...")
    matches_1, matches_2 = extract_and_match_features(
        img1, img2, max_corners=args.max_features)
    print(f"  Found {len(matches_1)} good matches")

    if len(matches_1) < 8:
        print("Error: Not enough matches found. Need at least 8.")
        sys.exit(1)

    # Save matches visualization
    if args.matches_vis:
        vis = draw_matches_on_equirectangular(img1, img2, matches_1, matches_2)
        cv2.imwrite(args.matches_vis, vis)
        print(f"  Matches visualization saved to: {args.matches_vis}")

    # Step 2: Convert pixel matches to bearing vectors
    print(f"\n[Step 2] Converting pixel matches to bearing vectors...")
    cam = Sphere(shape=shape)
    bearings_1 = pixels_to_bearings(matches_1, cam)  # (3, N)
    bearings_2 = pixels_to_bearings(matches_2, cam)  # (3, N)
    print(f"  Bearing vectors shape: {bearings_1.shape}")

    # Step 3: Estimate relative pose
    print(f"\n[Step 3] Estimating relative camera pose using '{args.method}'...")
    cam_pose, n_inliers = estimate_relative_pose(
        bearings_1, bearings_2,
        method=args.method,
        residual_threshold=args.residual_threshold,
        expected_inliers=args.expected_inliers,
    )

    # Extract rotation and translation
    R = cam_pose[:3, :3]
    t = cam_pose[:3, 3]
    roll, pitch, yaw = rotation_matrix_to_euler(R)

    print(f"\n{'='*50}")
    print(f"  RESULTS")
    print(f"{'='*50}")
    print(f"  Rotation (Euler angles):")
    print(f"    Roll:  {roll:+.4f}°")
    print(f"    Pitch: {pitch:+.4f}°")
    print(f"    Yaw:   {yaw:+.4f}°")
    print(f"  Translation direction: [{t[0]:+.4f}, {t[1]:+.4f}, {t[2]:+.4f}]")
    print(f"  Translation magnitude: {np.linalg.norm(t):.4f}")
    print(f"  Feature matches: {len(matches_1)}")
    print(f"  Inliers: {n_inliers}")
    print(f"{'='*50}")

    # Step 4: Warp image to align
    if args.output:
        print(f"\n[Step 4] Warping img2 to align with img1...")
        warped = warp_equirectangular(img2, cam_pose, shape)
        cv2.imwrite(args.output, warped)
        print(f"  Aligned image saved to: {args.output}")

        # Also save a blended comparison
        output_base = os.path.splitext(args.output)[0]
        blend = cv2.addWeighted(img1, 0.5, warped, 0.5, 0)
        cv2.imwrite(f"{output_base}_blend.png", blend)
        print(f"  Blended comparison saved to: {output_base}_blend.png")

    print("\nDone!")
    return cam_pose


if __name__ == '__main__':
    main()
