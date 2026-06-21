"""Generate a *synthetic* spider trajectory_mjwp.npz for smoke-testing the
mujoco_replay stage when no real retargeting output is on hand.

This is NOT real data — the upstream reconstruction+retargeting pipeline (GPU,
MuJoCo Warp) is what normally writes trajectory_mjwp.npz. This script just emits
the documented spider qpos layout so replay_retarget.py has something to load,
IK-solve, and play in the viser GUI:

  qpos[f] is length 35:
    [0:3]   wrist xyz   (3 slide joints, spider world frame, metres)
    [3:6]   wrist Rx,Ry,Rz  (3 hinge joints, intrinsic XYZ-Euler, radians)
    [6:28]  22 Sharpa finger joints (radians)
    [28:35] object free joint (7-dof, ignored by replay_retarget.py)

The wrist traces a small downward "pick" arc (a few cm — well inside the UR3e
reach once anchored by the workspace preset) with a gentle pitch nod, and the
fingers run an open -> close -> open grasp envelope. Default 400 frames @ 5 ms.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def make_qpos(n_frames: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n_frames)  # normalized time 0..1
    qpos = np.zeros((n_frames, 35), dtype=np.float64)

    # --- wrist translation (spider world frame). Small motion; the workspace
    # transform in replay_retarget.py re-anchors qpos[start_frame, 0:3] onto the
    # arm's preset world position, so only the *relative* shape matters here. ---
    # A gentle reach out in +y, then back, with a downward dip in z mid-motion.
    bell = np.sin(np.pi * t)              # 0 -> 1 -> 0
    qpos[:, 0] = 0.02 * np.sin(2 * np.pi * t)   # x: small sway   (+/- 2 cm)
    qpos[:, 1] = 0.04 * bell                    # y: reach out    (0 -> 4 cm)
    qpos[:, 2] = -0.025 * bell                  # z: dip down     (0 -> -2.5 cm)

    # --- wrist rotation (Rx, Ry, Rz). A gentle pitch nod about Y so there is
    # visible orientation change for IK to track. ---
    qpos[:, 3] = 0.0                            # roll  (Rx)
    qpos[:, 4] = 0.15 * bell                    # pitch (Ry), up to ~9 deg
    qpos[:, 5] = 0.0                            # yaw   (Rz)

    # --- 22 finger joints: open -> close -> open grasp envelope. Per-joint
    # scale so the curl looks hand-like rather than every joint moving in
    # lockstep. Order matches replay_retarget._resolve_indices finger_joints. ---
    grasp = 0.5 * (1.0 - np.cos(2 * np.pi * t))  # 0 -> 1 -> 0 (close then open)
    # Rough per-joint amplitudes (rad): flexion joints curl most, abduction
    # (AA) joints barely move. 22 values, thumb->index->middle->ring->pinky.
    amp = np.array([
        0.6, 0.2, 0.7, 0.1, 0.8,     # thumb: CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP
        0.9, 0.1, 0.9, 0.7,          # index: MCP_FE, MCP_AA, PIP, DIP
        0.9, 0.1, 0.9, 0.7,          # middle
        0.9, 0.1, 0.9, 0.7,          # ring
        0.2, 0.9, 0.1, 0.9, 0.7,     # pinky: CMC, MCP_FE, MCP_AA, PIP, DIP
    ])
    qpos[:, 6:28] = grasp[:, None] * amp[None, :]

    # --- object free joint [28:35]: unused by replay_retarget; leave xyz=0 and
    # a valid identity quaternion (wxyz) just so the slot is well-formed. ---
    qpos[:, 28] = 0.0
    qpos[:, 29] = 0.0
    qpos[:, 30] = 0.0
    qpos[:, 31] = 1.0  # quat w
    return qpos


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("trajectory_mjwp.npz"))
    p.add_argument("--frames", type=int, default=400)
    args = p.parse_args()

    qpos = make_qpos(args.frames)
    np.savez(args.out, qpos=qpos)
    print(
        f"Wrote {args.out}  qpos shape={qpos.shape} "
        f"(wrist xyz/rpy + 22 fingers + object slot)"
    )


if __name__ == "__main__":
    main()
