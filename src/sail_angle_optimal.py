import os
import sys

# Make imports robust when running the file directly from VS Code (Run button)
# VS Code may set the working directory to the workspace root; ensure the
# `src` directory (this file's directory) is on sys.path so `from simulation`
# finds the sibling module.
sys.path.insert(0, os.path.dirname(__file__))

import casadi as ca
import numpy as np
from simulation import AIR_DENSITY, GRAVITY, MASS, SAIL_AREA, SAIL_HEIGHT


def sail_angle_optimal(apparent_wind, vel_x, vel_y, roll):
    """Calculate optimal sail angle using CasADi NLP solver.

    Note: this function builds a tiny NLP to find a scalar sail angle `s`.
    """
    # Parameters
    alpha_aw = apparent_wind
    C_N = 2.0
    h = SAIL_HEIGHT
    rho_a = AIR_DENSITY
    A_s = SAIL_AREA
    GM_t = 0.1  # Transverse metacentric height (example value)

    # Decision variable
    s = ca.MX.sym('s')

    # Aerodynamic term
    f1 = C_N * ca.sin(alpha_aw - s)

    # Dynamic lever (avoid accidental precedence issues by grouping velocity square)
    vel_sq = vel_x**2 + vel_y**2
    lambda1 = -0.5 * h * s * rho_a * A_s * vel_sq

    # Restoring moment term (numeric sin/cos for small roll provided as floats)
    g_eta = GRAVITY * MASS * GM_t * np.sin(roll) * np.cos(roll) / (lambda1 + 1e-12)

    objective = f1 * ca.sin(s)
    constraint = f1 * ca.cos(s) - g_eta

    # NLP
    nlp = {'x': s, 'f': objective, 'g': constraint}

    # Solver
    opts = {"ipopt.print_level": 0, "print_time": False}
    solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

    # Bounds and initial guess
    lbx = -np.pi
    ubx = np.pi
    lbg = 0.0
    ubg = 0.0
    x0 = 0.5

    # Solve
    sol = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    s_opt = float(sol['x'])
    min_value = float(sol['f'])
    #print(f"Optimal s: {s_opt:.4f}")
    #print(f"Minimum objective value: {min_value:.4f}")

    if abs(s_opt) >= np.pi:
        s_opt = abs(s_opt + np.pi) % (2 * np.pi) - np.pi
        s_opt = np.clip(s_opt, -np.pi/2, np.pi/2)

    return s_opt


if __name__ == "__main__":
    # Example usage
    apparent_wind = np.radians(30)  # 30 degrees in radians
    vel_x = 5.0  # m/s
    vel_y = 1.0  # m/s
    roll = np.radians(10)  # 10 degrees in radians
    sail_angle_optimal(apparent_wind, vel_x, vel_y, roll)