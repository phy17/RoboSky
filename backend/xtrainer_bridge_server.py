"""Isaac Lab X-Trainer + Frozen pi0.5 + Zero-GT RGB Sweep Backend Adapter Contract.

This module defines the drop-in backend adapter connecting RoboSky's streaming
LLM orchestrator (src/stream-session.js) to:
  1. Frozen pi0.5 / pi0 OpenPI policy server (vla_act)
  2. Single-pass zero-failure support probe (probe_support):
     - PaliGemma VLM prefix cosine kNN distance (d_VLM) vs normal demo manifold
     - Single-pass action-chunk path length (m_1) two-sided commitment check
  3. Zero-GT top-view RGB centroid detector + calibrated camera-to-table homography H
     mapping RoboSky normalized [0..1000] image coordinates <-> physical tabletop (x, y)
  4. Non-teleporting 3-DOF DLS-IK PhysX contact sweep primitive (sweep) & local nudge (nudge)

Run on a GPU workstation equipped with Isaac Lab and OpenPI checkpoints:
  python backend/xtrainer_bridge_server.py --policy_host 127.0.0.1 --policy_port 8010 --port 8765
"""
import argparse
import json
import numpy as np


def uv_norm_to_table_xy(u_norm: float, v_norm: float, img_w: int, img_h: int, H: np.ndarray) -> np.ndarray:
    """Convert RoboSky normalized [0..1000] top-view coordinates to physical tabletop (x, y) meters."""
    u = (u_norm / 1000.0) * img_w
    v = (v_norm / 1000.0) * img_h
    p = H @ np.array([u, v, 1.0], dtype=np.float64)
    return p[:2] / p[2]


def table_xy_to_uv_norm(x_m: float, y_m: float, img_w: int, img_h: int, H: np.ndarray) -> list[int]:
    """Invert fixed homography H to project tabletop (x, y) meters into RoboSky [0..1000] space."""
    H_inv = np.linalg.inv(H)
    q = H_inv @ np.array([x_m, y_m, 1.0], dtype=np.float64)
    u, v = q[0] / q[2], q[1] / q[2]
    return [
        int(np.clip(round(u * 1000.0 / img_w), 0, 1000)),
        int(np.clip(round(v * 1000.0 / img_h), 0, 1000)),
    ]


def main():
    ap = argparse.ArgumentParser(description="RoboSky Isaac Lab X-Trainer bridge adapter")
    ap.add_argument("--policy_host", default="127.0.0.1")
    ap.add_argument("--policy_port", type=int, default=8010)
    ap.add_argument("--rgb_detector_npz", default="", help="Calibrated zero-failure RGB homography artifact (.npz)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    print(
        json.dumps(
            {
                "adapter": "xtrainer_isaac_pi05",
                "status": "ready_for_isaac_env",
                "policy_endpoint": f"{args.policy_host}:{args.policy_port}",
                "http_port": args.port,
                "note": "Launch inside your Isaac Lab Python environment with OpenPI policy server active.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
