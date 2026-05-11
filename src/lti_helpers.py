"""
Lightweight Euler integration and a toy 8-state LTI used by comparison scripts.

This is **not** the hybrid sailboat linearization in `linearize_systems` — that is
documented there. Here `toy_sailboat_8state` is a hand-tuned demo matrix pair only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


def predict_trajectory_euler(
    A: np.ndarray,
    B: np.ndarray,
    x0: np.ndarray,
    u_sequence: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    x[k+1] = x[k] + dt * (A @ x[k] + B @ u[k]).

    **Warning:** Valid only for an LTI in *absolute* coordinates if the plant is
    actually linear in x, u. Jacobian linearization of a nonlinear system should
    use deviation coordinates or an affine term — see `linearize_systems` docs.
    """
    n = A.shape[0]
    m = u_sequence.shape[1]
    x_traj = np.zeros((n, m + 1))
    x_traj[:, 0] = np.asarray(x0, dtype=float).ravel()
    for k in range(m):
        x_traj[:, k + 1] = x_traj[:, k] + dt * (A @ x_traj[:, k] + B @ u_sequence[:, k])
    return x_traj


def toy_sailboat_8state_matrices() -> Tuple[np.ndarray, np.ndarray]:
    """Fixed 8×8 / 8×2 demo model (same as former `matrix_system.LinearSystem.from_sailboat_params`)."""
    A = np.array(
        [
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, -0.0667, 0, 0, 0, 0.5],
            [0, 0, 0, 0, -0.2, 0, -0.8, 0],
            [0, 0, 0, 0, 0, -0.2, -1.2, 0.2],
            [0, 0, 0, 0, 0, 0, -2, 0],
            [0, 0, 0, 0, 0, 0, 0, -1],
        ],
        dtype=float,
    )
    B = np.array(
        [
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
            [2, 0],
            [0, 1],
        ],
        dtype=float,
    )
    return A, B


@dataclass
class EulerLTI:
    """Minimal container for scripts that need `.predict_trajectory`."""

    A: np.ndarray
    B: np.ndarray
    dt: float

    @property
    def n_states(self) -> int:
        return self.A.shape[0]

    @property
    def n_inputs(self) -> int:
        return self.B.shape[1]

    def predict_trajectory(self, x0: np.ndarray, u_sequence: np.ndarray) -> np.ndarray:
        return predict_trajectory_euler(self.A, self.B, x0, u_sequence, self.dt)


def toy_sailboat_8state_system(dt: float = 0.1) -> EulerLTI:
    A, B = toy_sailboat_8state_matrices()
    return EulerLTI(A=A, B=B, dt=dt)


def controllability_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    cols = [B]
    Ap = np.eye(n)
    for _ in range(n - 1):
        Ap = A @ Ap
        cols.append(Ap @ B)
    return np.hstack(cols)


def is_controllable(A: np.ndarray, B: np.ndarray) -> bool:
    Cm = controllability_matrix(A, B)
    return np.linalg.matrix_rank(Cm) == A.shape[0]


def is_observable(A: np.ndarray, C: np.ndarray) -> bool:
    n = A.shape[0]
    rows = [C]
    Ap = np.eye(n)
    for _ in range(n - 1):
        Ap = A @ Ap
        rows.append(C @ Ap)
    O = np.vstack(rows)
    return np.linalg.matrix_rank(O) == n
