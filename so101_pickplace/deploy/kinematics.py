"""Self-contained Forward Kinematics in robot base frame for SO-101 deployment."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


class Kinematics:
    """5-DOF arm forward kinematics returning TCP position and rotation in robot base frame."""

    def __init__(self, tcp: tuple[float, float, float] = (0.0071, 0.0, -0.09)):
        self.tcp = np.array(tcp, dtype=np.float64)
        self.frames: list[tuple[np.ndarray, np.ndarray]] = []
        data = json.loads((Path(__file__).resolve().parent / "so101_kinematics.json").read_text(encoding="utf-8"))
        for j in data[:5]:
            def _mat(pose: dict) -> np.ndarray:
                a = np.eye(4)
                q = pose["q"]  # wxyz
                a[:3, :3] = Rotation.from_quat(q[1:] + q[:1]).as_matrix()
                a[:3, 3] = pose["p"]
                return a

            self.frames.append((_mat(j["parent"]), np.linalg.inv(_mat(j["child"]))))

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = np.eye(4)
        for v, (p, c) in zip(q, self.frames):
            r = np.eye(4)
            r[:3, :3] = Rotation.from_rotvec([0.0, 0.0, float(v)]).as_matrix()
            a = a @ p @ r @ c
        return a[:3, 3] + a[:3, :3] @ self.tcp, a[:3, :3]
