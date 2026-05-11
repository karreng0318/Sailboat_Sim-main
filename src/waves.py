"""JONSWAP sea spectrum generator and simple surface sampler.

This module provides a lightweight JONSWAP implementation that generates
directional wave fields via superposition of Fourier components. The API
matches the previous PM class: use `surface(x,y,t)` to get elevation and
gradients and `sample_wave()` for a quick summary (length/direction/amplitude).
"""
from math import pi, cos, sin
import numpy as np


class JONSWAP:
    """A simple JONSWAP directional sea model.

    Parameters
    - wind_speed: characteristic wind speed at 10 m (m/s). Controls peak freq.
    - wind_dir: direction from which the wind comes (radians, earth frame).
    - gamma: peak enhancement factor (typical 3.3)
    - num_components: number of Fourier components used for synthesis.
    - seed: RNG seed.
    """

    def __init__(self, wind_speed=8.0, wind_dir=0.0, gamma=3.3, num_components=256, seed=None, target_Hs=None):
        self.wind_speed = float(wind_speed)
        self.wind_dir = float(wind_dir)
        self.gamma = float(gamma)
        self.num_components = int(num_components)
        self.rng = np.random.default_rng(seed)

        # gravity
        self.g = 9.81

        # peak (angular) frequency estimate from wind speed
        fp = self.g / (2 * pi * max(0.1, self.wind_speed))
        self.omega_p = 2 * pi * fp

        # generate angular frequency components around peak
        ome_low = 0.2 * self.omega_p
        ome_high = 3.0 * self.omega_p
        self.omega = np.linspace(ome_low, ome_high, self.num_components)

        # directions sampled with a mild spread around wind direction
        # using von Mises for directional concentration
        self.dirs = self.rng.vonmises(self.wind_dir, kappa=2.0, size=self.num_components)

        # JONSWAP spectral density S(omega)
        alpha = 0.0081  # empirical constant similar to PM
        sigma_a = 0.07
        sigma_b = 0.09
        omega = self.omega
        omega_p = self.omega_p
        r = np.where(omega <= omega_p,
                     np.exp(- (omega - omega_p)**2 / (2 * sigma_a**2 * omega_p**2)),
                     np.exp(- (omega - omega_p)**2 / (2 * sigma_b**2 * omega_p**2)))

        S = alpha * self.g**2 / omega**5 * np.exp(-1.25 * (omega_p / omega)**4) * (self.gamma ** r)

        # directional spreading D(theta) approximated by cos^2 around wind_dir
        D = np.maximum(0.0, np.cos(self.dirs - self.wind_dir))**2

        # spectral bin width (omega-space)
        delta_omega = np.mean(np.diff(self.omega)) if self.num_components > 1 else self.omega[0]

        # Normalize spectrum to target_Hs if provided
        if target_Hs is not None and target_Hs > 0:
            # zeroth moment m0 = 
            m0 = np.sum(S * delta_omega)
            if m0 > 0:
                m0_target = (target_Hs / 4.0)**2
                scale = m0_target / m0
                S = S * scale

        # Normalize directional spreading so integral D dtheta = 1
        # approximate dtheta using number of components (assumes roughly uniform sampling)
        delta_theta = 2 * pi / max(1, self.num_components)
        D_sum = np.sum(D) * delta_theta
        if D_sum > 0:
            D = D / D_sum

        # complex amplitudes (linear superposition)
        phases = self.rng.uniform(0, 2 * pi, size=self.num_components)
        # amplitudes scale with sqrt(S * delta_omega * D)
        self.amps = np.sqrt(2 * S * delta_omega * D) * np.exp(1j * phases)

        # wavelengths (via dispersion: k = omega^2 / g -> lambda = 2*pi/k)
        ks = self.omega**2 / self.g
        self.wavelengths = 2 * pi / ks

    def surface(self, x, y, t):
        """Evaluate surface elevation and horizontal gradients at x,y,t.

        Returns (eta, grad_x, grad_y)
        """
        g = self.g
        eta = 0.0
        grad_x = 0.0
        grad_y = 0.0
        for amp, omega_i, dir_i in zip(self.amps, self.omega, self.dirs):
            k = omega_i**2 / g
            kx = k * cos(dir_i)
            ky = k * sin(dir_i)
            phase = kx * x + ky * y - omega_i * t
            A = np.real(amp)
            eta += A * np.cos(phase)
            grad_x += -A * kx * np.sin(phase)
            grad_y += -A * ky * np.sin(phase)

        return float(eta), float(grad_x), float(grad_y)

    def sample_wave(self):
        """Return a simple Wave-like summary (length, direction, amplitude).

        length: dominant wavelength, direction: mean direction, amplitude: RMS energy estimate
        """
        energy = np.abs(self.amps)**2
        idx = int(np.argmax(energy))
        length = float(self.wavelengths[idx])
        direction = float(self.dirs[idx])
        amplitude = float(np.sqrt(np.mean(energy)))
        return {'length': length, 'direction': direction, 'amplitude': amplitude}


def apply_linear_wave_surface_displacement(x_column, wave, t_sim, horizontal_scale_m):
    """Kinematic wave offset for the **linear YAML-LTI** plant (not wave forces).

    If ``wave`` exposes ``surface(x, y, t) -> (eta, grad_x, grad_y)`` (e.g. :class:`JONSWAP`),
    set heave (state index 2, ``simulation.POS_Z``) to ``eta`` and add
    ``horizontal_scale_m * (grad_x, grad_y)`` to horizontal position (indices 0, 1).

    The full nonlinear simulation uses force-based wave influence instead.

    ``horizontal_scale_m <= 0`` or a wave object without ``surface`` is a no-op.

    Returns ``True`` if displacement was applied.
    """
    if wave is None:
        return False
    try:
        hs = float(horizontal_scale_m)
    except (TypeError, ValueError):
        return False
    if hs <= 0.0:
        return False
    surf = getattr(wave, 'surface', None)
    if surf is None or not callable(surf):
        return False
    try:
        px = float(x_column[0])
        py = float(x_column[1])
        eta, gx, gy = surf(px, py, float(t_sim))
        x_column[2] = float(eta)
        x_column[0] = px + hs * float(gx)
        x_column[1] = py + hs * float(gy)
        return True
    except Exception:
        return False
