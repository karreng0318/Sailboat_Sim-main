"""Simple wind gust generator (Ornstein-Uhlenbeck) providing gust vectors in x/y.

Usage:
    g = GustGenerator(tau=5.0, sigma=1.0, seed=0)
    gx, gy = g.step(dt)
"""
import numpy as np


class GustGenerator:
    def __init__(self, tau=5.0, sigma=1.0, seed=None, enabled=True):
        self.tau = float(tau)
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)
        self.u_x = 0.0
        self.u_y = 0.0
        self.enabled = bool(enabled)

    def step(self, dt):
        """Advance the OU process by dt and return gust vector (gx, gy).

        du = -(u/tau) dt + sigma * sqrt(dt) * N(0,1)
        """
        if not self.enabled:
            return 0.0, 0.0

        sqrt_dt = np.sqrt(max(dt, 0.0))
        # update x
        self.u_x += -(self.u_x / self.tau) * dt + self.sigma * sqrt_dt * self.rng.standard_normal()
        self.u_y += -(self.u_y / self.tau) * dt + self.sigma * sqrt_dt * self.rng.standard_normal()
        return float(self.u_x), float(self.u_y)

    def reset(self):
        self.u_x = 0.0
        self.u_y = 0.0
