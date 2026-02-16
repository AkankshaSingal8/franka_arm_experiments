#!/usr/bin/env python3
"""
grid_capture.py
---------------
Move xArm end-effector to each point on the printed grid and capture
stereo images from ZED Mini.

Usage:
  1. Run the script
  2. Manually jog the arm to two calibration points on the grid
  3. Script computes grid→arm mapping and runs the serpentine scan
  4. Images saved to left/ and right/ folders with metadata JSON

Requirements:
  pip install xarm-python-sdk pyzed numpy opencv-python
"""

from xarm.wrapper import XArmAPI
import pyzed.sl as sl
import numpy as np
import cv2
import time
import os
import json
from pathlib import Path
from datetime import datetime


# =====================================================================
# CONFIGURATION — edit these to match your setup
# =====================================================================
XARM_IP = "192.168.1.241"

# Grid definition (in cm, matching the PDF)
X_MIN_CM, X_MAX_CM = 35.0, 65.0
Y_MIN_CM, Y_MAX_CM = -10.3, 10.5
X_STEP_CM = 5.0
N_Y_POINTS = 9  # linspace from Y_MIN to Y_MAX

# End-effector Z height above table (mm) — kept constant during scan
Z_HEIGHT_MM = 200.0

# End-effector orientation (degrees) — straight down
# Adjust these to match your gripper's "looking down" orientation
EE_ROLL = 180.0
EE_PITCH = 0.0
EE_YAW = 0.0

# Motion parameters
MOVE_SPEED = 50       # mm/s (conservative)
SETTLE_TIME = 1.0     # seconds to wait after reaching each point
SAVE_DIR = Path("./grid_captures")

# =====================================================================
# Grid generation
# =====================================================================

def generate_grid_points():
    """Generate the 7x9 grid in cm, returned in serpentine order."""
    x_points = np.arange(X_MIN_CM, X_MAX_CM + X_STEP_CM / 2, X_STEP_CM)
    y_points = np.linspace(Y_MIN_CM, Y_MAX_CM, N_Y_POINTS)

    grid = []
    for i, x in enumerate(x_points):
        ys = y_points if i % 2 == 0 else y_points[::-1]  # serpentine
        for y in ys:
            grid.append((float(x), float(y)))

    print(f"Grid: {len(x_points)} x {len(y_points)} = {len(grid)} points")
    print(f"  X: {x_points[0]:.1f} to {x_points[-1]:.1f} cm, step {X_STEP_CM} cm")
    print(f"  Y: {y_points[0]:.2f} to {y_points[-1]:.2f} cm, step {y_points[1]-y_points[0]:.2f} cm")
    return grid, x_points, y_points


# =====================================================================
# Coordinate mapping: grid (cm) → arm (mm)
# =====================================================================

class GridToArmMapper:
    """Maps 2D grid coordinates (cm) to xArm Cartesian coordinates (mm).

    We calibrate by recording the arm pose at two known grid points:
      P1 = grid origin corner
      P2 = a second point along one axis (ideally the far X corner)

    This gives us an offset + scale + rotation in the XY plane.
    For simplicity we assume the grid is roughly aligned with the arm's
    XY axes (no large rotation). If there's a rotation, the 2-point
    calibration handles it.
    """

    def __init__(self):
        self.ready = False
        self.origin_arm = None   # arm (x,y) at grid origin
        self.origin_grid = None  # grid (x,y) at grid origin
        self.arm_x_per_grid_cm = None  # arm mm per grid cm, X direction
        self.arm_y_per_grid_cm = None  # arm mm per grid cm, Y direction
        # For rotation-aware mapping
        self.R = None  # 2x2 rotation+scale matrix

    def calibrate_two_point(self, grid_p1, arm_p1, grid_p2, arm_p2):
        """Calibrate using two points.

        Args:
            grid_p1: (x_cm, y_cm) first grid point
            arm_p1:  (x_mm, y_mm) arm position at grid_p1
            grid_p2: (x_cm, y_cm) second grid point
            arm_p2:  (x_mm, y_mm) arm position at grid_p2
        """
        self.origin_grid = np.array(grid_p1)
        self.origin_arm = np.array(arm_p1)

        dg = np.array(grid_p2) - np.array(grid_p1)  # grid delta (cm)
        da = np.array(arm_p2) - np.array(arm_p1)     # arm delta (mm)

        grid_dist = np.linalg.norm(dg)
        arm_dist = np.linalg.norm(da)

        if grid_dist < 1e-6:
            raise ValueError("Calibration points are too close on the grid")

        # Scale: mm per cm
        scale = arm_dist / grid_dist

        # Rotation angle from grid frame to arm frame
        angle_grid = np.arctan2(dg[1], dg[0])
        angle_arm = np.arctan2(da[1], da[0])
        theta = angle_arm - angle_grid

        # Build rotation+scale matrix
        c, s = np.cos(theta), np.sin(theta)
        self.R = scale * np.array([[c, -s],
                                    [s,  c]])

        self.ready = True
        print(f"\nCalibration results:")
        print(f"  Scale: {scale:.2f} mm/cm")
        print(f"  Rotation: {np.degrees(theta):.2f} degrees")
        print(f"  Grid origin ({grid_p1[0]:.1f}, {grid_p1[1]:.1f}) cm")
        print(f"    → Arm ({arm_p1[0]:.1f}, {arm_p1[1]:.1f}) mm")

    def grid_to_arm(self, grid_x_cm, grid_y_cm):
        """Convert grid point (cm) to arm XY (mm).

        Returns:
            (arm_x_mm, arm_y_mm)
        """
        if not self.ready:
            raise RuntimeError("Mapper not calibrated")

        dg = np.array([grid_x_cm, grid_y_cm]) - self.origin_grid
        da = self.R @ dg
        arm_xy = self.origin_arm + da
        return float(arm_xy[0]), float(arm_xy[1])


# =====================================================================
# Robot helpers
# =====================================================================

def connect_arm(ip: str):
    arm = XArmAPI(ip)
    print(f"Connected to xArm at {ip}")
    return arm


def enable_arm(arm: XArmAPI):
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(enable=True)
    arm.set_mode(0)
    arm.set_state(state=0)
    time.sleep(0.5)

    code, state = arm.get_state()
    if state == 4:
        print("Arm in STOP state, recovering...")
        arm.set_state(state=0)
        time.sleep(0.5)
    print("Arm enabled")


def get_arm_xy(arm: XArmAPI):
    """Return current (x, y) in mm."""
    code, pos = arm.get_position()
    if code != 0:
        raise RuntimeError(f"get_position failed: code {code}")
    return pos[0], pos[1]


def get_arm_pose(arm: XArmAPI):
    """Return full pose [x,y,z,r,p,y]."""
    code, pos = arm.get_position()
    if code != 0:
        raise RuntimeError(f"get_position failed: code {code}")
    return pos


def move_to(arm: XArmAPI, x, y, z, roll, pitch, yaw, speed=MOVE_SPEED):
    """Move arm to Cartesian pose. Returns True on success."""
    code = arm.set_position(
        x=x, y=y, z=z,
        roll=roll, pitch=pitch, yaw=yaw,
        speed=speed, mvacc=200,
        wait=True, radius=-1.0
    )
    if code != 0:
        print(f"  Move FAILED (code {code})")
        code, state = arm.get_state()
        code, err = arm.get_err_warn_code()
        print(f"  State: {state}, Error: {err[0]}, Warning: {err[1]}")
        return False
    return True


# =====================================================================
# ZED Mini helpers
# =====================================================================

def init_zed():
    """Initialize ZED Mini camera."""
    print("Initializing ZED Mini...")
    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.camera_fps = 30
    init_params.depth_mode = sl.DEPTH_MODE.NONE  # We only need stereo RGB
    init_params.coordinate_units = sl.UNIT.METER

    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"ZED open failed: {err}")
    print("ZED Mini ready")
    return zed


def capture_stereo(zed, left_dir, right_dir, filename):
    """Capture and save left/right images.

    Args:
        zed: ZED camera object
        left_dir: Path for left images
        right_dir: Path for right images
        filename: e.g. "grid_x35.0_y-10.3.png"

    Returns:
        True on success
    """
    runtime = sl.RuntimeParameters()
    img_left = sl.Mat()
    img_right = sl.Mat()

    if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
        print("  ZED grab failed")
        return False

    zed.retrieve_image(img_left, sl.VIEW.LEFT)
    zed.retrieve_image(img_right, sl.VIEW.RIGHT)

    left_np = img_left.get_data()
    right_np = img_right.get_data()

    cv2.imwrite(str(left_dir / filename), left_np)
    cv2.imwrite(str(right_dir / filename), right_np)
    return True


# =====================================================================
# Calibration procedure
# =====================================================================

def run_calibration(arm: XArmAPI):
    """Interactive 2-point calibration.

    Returns:
        GridToArmMapper (calibrated)
    """
    mapper = GridToArmMapper()

    print("\n" + "=" * 60)
    print("CALIBRATION — 2-point grid-to-arm mapping")
    print("=" * 60)

    # --- Point 1: grid origin ---
    grid_p1 = (X_MIN_CM, Y_MIN_CM)
    print(f"\nStep 1: Jog the arm so the end-effector tip is directly")
    print(f"        above the grid origin point ({grid_p1[0]}, {grid_p1[1]}) cm.")
    print(f"        This is the BOTTOM-LEFT corner of the grid.")
    input("        Press ENTER when ready...")

    arm_p1 = get_arm_xy(arm)
    print(f"  Recorded arm position: ({arm_p1[0]:.1f}, {arm_p1[1]:.1f}) mm")

    # --- Point 2: far X corner (same Y row) ---
    grid_p2 = (X_MAX_CM, Y_MIN_CM)
    print(f"\nStep 2: Jog the arm to the point ({grid_p2[0]}, {grid_p2[1]}) cm.")
    print(f"        This is the BOTTOM-RIGHT corner of the grid.")
    print(f"        (Move along the X axis only.)")
    input("        Press ENTER when ready...")

    arm_p2 = get_arm_xy(arm)
    print(f"  Recorded arm position: ({arm_p2[0]:.1f}, {arm_p2[1]:.1f}) mm")

    # Compute mapping
    mapper.calibrate_two_point(grid_p1, arm_p1, grid_p2, arm_p2)

    # --- Verify with a third point (optional) ---
    print(f"\nVerification: move arm to grid center ({(X_MIN_CM+X_MAX_CM)/2:.1f}, "
          f"{(Y_MIN_CM+Y_MAX_CM)/2:.1f}) cm.")
    print("Or press ENTER to skip verification...")
    resp = input("Type 'v' to verify, or ENTER to skip: ").strip()

    if resp.lower() == 'v':
        expected = mapper.grid_to_arm((X_MIN_CM + X_MAX_CM) / 2,
                                       (Y_MIN_CM + Y_MAX_CM) / 2)
        actual = get_arm_xy(arm)
        err = np.linalg.norm(np.array(expected) - np.array(actual))
        print(f"  Expected arm pos: ({expected[0]:.1f}, {expected[1]:.1f}) mm")
        print(f"  Actual arm pos:   ({actual[0]:.1f}, {actual[1]:.1f}) mm")
        print(f"  Error: {err:.1f} mm")
        if err > 20:
            print("  WARNING: Error > 20mm. Consider recalibrating.")

    return mapper


# =====================================================================
# Main capture loop
# =====================================================================

def run_capture(arm: XArmAPI, zed, mapper: GridToArmMapper):
    """Execute the full grid scan and image capture."""

    grid, x_pts, y_pts = generate_grid_points()

    # Create output directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = SAVE_DIR / f"run_{timestamp}"
    left_dir = run_dir / "left"
    right_dir = run_dir / "right"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    # Get the arm's current orientation to preserve it (or use configured defaults)
    current_pose = get_arm_pose(arm)
    roll = EE_ROLL
    pitch = EE_PITCH
    yaw = EE_YAW
    z_mm = Z_HEIGHT_MM

    metadata = {
        "timestamp": timestamp,
        "grid": {
            "x_min_cm": X_MIN_CM, "x_max_cm": X_MAX_CM, "x_step_cm": X_STEP_CM,
            "y_min_cm": Y_MIN_CM, "y_max_cm": Y_MAX_CM, "n_y": N_Y_POINTS,
            "total_points": len(grid),
        },
        "ee_z_mm": z_mm,
        "ee_orientation_deg": [roll, pitch, yaw],
        "captures": [],
    }

    print(f"\n{'='*60}")
    print(f"Starting grid capture: {len(grid)} points")
    print(f"  Output: {run_dir}")
    print(f"  Z height: {z_mm} mm  |  Speed: {MOVE_SPEED} mm/s")
    print(f"{'='*60}\n")

    successes = 0
    failures = 0

    for idx, (gx, gy) in enumerate(grid):
        # Convert grid → arm
        arm_x, arm_y = mapper.grid_to_arm(gx, gy)

        filename = f"grid_x{gx:.1f}_y{gy:.1f}.png"
        print(f"[{idx+1}/{len(grid)}] Grid ({gx:.1f}, {gy:.1f}) cm "
              f"→ Arm ({arm_x:.1f}, {arm_y:.1f}, {z_mm:.0f}) mm ... ",
              end="", flush=True)

        # Move
        ok = move_to(arm, arm_x, arm_y, z_mm, roll, pitch, yaw)
        if not ok:
            print("SKIP (move failed)")
            failures += 1
            metadata["captures"].append({
                "index": idx, "grid_cm": [gx, gy],
                "arm_mm": [arm_x, arm_y, z_mm],
                "status": "move_failed",
            })
            continue

        # Settle
        time.sleep(SETTLE_TIME)

        # Capture
        captured = capture_stereo(zed, left_dir, right_dir, filename)
        if not captured:
            print("SKIP (capture failed)")
            failures += 1
            metadata["captures"].append({
                "index": idx, "grid_cm": [gx, gy],
                "arm_mm": [arm_x, arm_y, z_mm],
                "status": "capture_failed",
            })
            continue

        # Record actual pose
        actual_pose = get_arm_pose(arm)

        print("OK")
        successes += 1
        metadata["captures"].append({
            "index": idx,
            "grid_cm": [gx, gy],
            "target_arm_mm": [arm_x, arm_y, z_mm],
            "actual_arm_mm": list(actual_pose),
            "filename": filename,
            "status": "ok",
        })

    # Save metadata
    meta_path = run_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Grid capture complete!")
    print(f"  Successes: {successes}/{len(grid)}")
    print(f"  Failures:  {failures}/{len(grid)}")
    print(f"  Left imgs: {left_dir}")
    print(f"  Right imgs: {right_dir}")
    print(f"  Metadata: {meta_path}")
    print(f"{'='*60}")


# =====================================================================
# Entry point
# =====================================================================

def main():
    print("=" * 60)
    print("Grid Capture — xArm + ZED Mini")
    print("=" * 60)

    # Connect hardware
    arm = connect_arm(XARM_IP)
    enable_arm(arm)

    zed = init_zed()

    try:
        # Phase 1: Calibrate
        mapper = run_calibration(arm)

        # Confirm before scanning
        print(f"\nReady to scan {7 * N_Y_POINTS} grid points at Z={Z_HEIGHT_MM}mm.")
        print("The arm will move automatically. Ensure workspace is clear.")
        resp = input("Start scan? (y/n): ").strip()
        if resp.lower() != 'y':
            print("Aborted.")
            return

        # Phase 2: Capture
        run_capture(arm, zed, mapper)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")

    finally:
        zed.close()
        print("ZED closed")
        arm.disconnect()
        print("Arm disconnected")


if __name__ == "__main__":
    main()