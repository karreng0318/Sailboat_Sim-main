"""Path-following env with MPC-matched observations (run.py reference + horizon target)."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from mpc_rl_alignment import mpc_aligned_obs_features, run_py_path1_mpc
from sailboat_gym_env import HULL_SPEED, SailboatGymEnv


class SailboatMPCAlignedEnv(SailboatGymEnv):
    """
    Same nonlinear plant and reward as ``SailboatGymEnv``, but:

    * Reference progress rule matches ``run.simulate`` / MPC (instant projection on open paths).
    * Observations include lookahead bearing/distance AND first MPC arclength-horizon target.
    """

    OBS_DIM = 20

    def __init__(self, **kwargs):
        kwargs.setdefault("tacking_guidance", False)
        kwargs.setdefault("tiered_reward", False)
        kwargs.setdefault("reference_progress_mode", "instant")
        super().__init__(**kwargs)
        self._mpc_ref = run_py_path1_mpc()
        self._obs_dim = self.OBS_DIM
        self.observation_space = spaces.Box(
            low=-np.ones(self.OBS_DIM, dtype=np.float32) * 5.0,
            high=np.ones(self.OBS_DIM, dtype=np.float32) * 5.0,
            dtype=np.float32,
        )

    def _obs_from_err(self, state, err, rudder_cmd, sail_cmd):
        return mpc_aligned_obs_features(
            self._path_geom,
            self._traj_xy,
            state,
            __import__("simulation").environment,
            self._mpc_ref,
            path_closed=bool(self._path_closed),
            rudder_cmd=rudder_cmd,
            sail_cmd=sail_cmd,
            max_rudder=self.max_rudder,
            max_sail=self.max_sail,
            hull_speed=HULL_SPEED,
        )
