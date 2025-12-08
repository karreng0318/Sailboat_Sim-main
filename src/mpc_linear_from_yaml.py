"""
Simple linear MPC built from physical parameters in sim_params_config.yaml.
This module derives a discrete-time linear model A_d, B_d from the simulation
parameters (imported from `simulation.py`) and implements a finite-horizon LQR
controller (Riccati recursion) to produce a control action (rudder, sail).

The implementation is intentionally lightweight (no external QP solver) and
serves as a fast baseline MPC suitable for real-time testing.

State used (n=8): [px, py, yaw, vx, vy, yaw_rate, rudder_angle, sail_angle]
Control (m=2): desired rudder_cmd, desired sail_cmd (actuator first-order dynamics
are included in the state equations).

Author: GitHub Copilot (agent)
"""

from dataclasses import dataclass
import numpy as np
import math
try:
    import osqp
    from scipy import sparse
    OSQP_AVAILABLE = True
except Exception:
    OSQP_AVAILABLE = False

# Import physical parameters from simulation.py
try:
    from simulation import (
        ALONG_DAMPING, TRANSVERSE_DAMPING, YAW_TIMECONSTANT,
        WATER_DENSITY, AIR_DENSITY, RUDDER_BLADE_AREA, RUDDER_STRETCHING,
        SAIL_AREA, SAIL_STRETCHING, DISTANCE_COG_RUDDER, DISTANCE_COG_SAIL_PRESSURE_POINT,
        MASS, MOI_Z, DISTANCE_MAST_SAIL_PRESSURE_POINT
    )
except Exception:
    # Fallback defaults in case simulation.py cannot be imported
    ALONG_DAMPING = 15.0
    TRANSVERSE_DAMPING = 5.0
    YAW_TIMECONSTANT = 5.0
    WATER_DENSITY = 1000.0
    AIR_DENSITY = 1.225
    RUDDER_BLADE_AREA = 0.13
    RUDDER_STRETCHING = 1.0
    SAIL_AREA = 6.4
    SAIL_STRETCHING = 1.0
    DISTANCE_COG_RUDDER = 1.24
    DISTANCE_COG_SAIL_PRESSURE_POINT = 0.43
    MASS = 350.0
    MOI_Z = 1066.0
    DISTANCE_MAST_SAIL_PRESSURE_POINT = 0.68


@dataclass
class LinearMPCConfig:
    horizon: int = 10
    dt: float = 0.1
    Q_pos: float = 150.0  # position weight
    Q_yaw: float = 1000
    Q_vel: float = 1000
    Q_act: float = 1000
    R_control: float = 1000
    rudder_limit: float = math.pi/3
    sail_limit: float = math.pi


class LinearMPCFromYAML:
    def __init__(self, cfg: LinearMPCConfig = None):
        self.cfg = cfg if cfg is not None else LinearMPCConfig()
        # Build linear model A_d, B_d from YAML/physics
        self.A_d, self.B_d = self._build_discrete_model(self.cfg.dt)
        # Preallocate solver handle if OSQP available
        self.osqp_solver = None

    def _build_discrete_model(self, dt: float):
        # state: [px, py, yaw, vx, vy, yaw_rate, rudder_angle, sail_angle]
        n = 8
        m = 2
        A = np.zeros((n, n))
        B = np.zeros((n, m))

        # Positions integrate velocities (approx)
        A[0, 3] = 1.0  # px_dot <- vx
        A[1, 4] = 1.0  # py_dot <- vy

        # yaw integrates yaw_rate
        A[2, 5] = 1.0

        # Damping on velocities using YAML parameters
        try:
            a_vx = -1.0 / float(ALONG_DAMPING)
        except Exception:
            a_vx = -0.2
        try:
            a_vy = -1.0 / float(TRANSVERSE_DAMPING)
        except Exception:
            a_vy = -0.3
        try:
            a_yaw = -1.0 / float(YAW_TIMECONSTANT)
        except Exception:
            a_yaw = -0.5

        # Continuous A for velocities
        A[3, 3] = a_vx
        A[4, 4] = a_vy
        A[5, 5] = a_yaw

        # Actuator state dynamics: rudder_angle_dot = -1/tau_r * rudder_angle + 1/tau_r * cmd
        try:
            tau_r = max(0.05, float(DISTANCE_COG_RUDDER) * 0.2)
        except Exception:
            tau_r = 0.5
        try:
            tau_s = max(0.05, float(DISTANCE_MAST_SAIL_PRESSURE_POINT) * 0.5)
        except Exception:
            tau_s = 1.0

        A[6, 6] = -1.0 / tau_r
        B[6, 0] = 1.0 / tau_r
        A[7, 7] = -1.0 / tau_s
        B[7, 1] = 1.0 / tau_s

        # Input influence on velocities and yaw rate (scale with physical params)
        try:
            rudder_coeff = (WATER_DENSITY * RUDDER_BLADE_AREA * float(RUDDER_STRETCHING))
            b_rudder_vy = -0.5 * rudder_coeff / float(MASS)
            b_rudder_yaw = -0.5 * rudder_coeff * float(DISTANCE_COG_RUDDER) / float(MOI_Z)
        except Exception:
            b_rudder_vy = -0.8
            b_rudder_yaw = -1.2

        try:
            sail_coeff = (AIR_DENSITY * SAIL_AREA * float(SAIL_STRETCHING))
            b_sail_vx = 0.5 * sail_coeff / float(MASS)
            b_sail_yaw = 0.5 * sail_coeff * float(DISTANCE_COG_SAIL_PRESSURE_POINT) / float(MOI_Z)
        except Exception:
            b_sail_vx = 0.6
            b_sail_yaw = 0.2

        # In continuous-time B
        B[3, 1] = b_sail_vx  # sail -> vx
        B[4, 0] = b_rudder_vy  # rudder -> vy
        B[5, 0] = b_rudder_yaw
        B[5, 1] = b_sail_yaw

        # Discretize with simple forward Euler: A_d = I + dt*A, B_d = dt*B
        I = np.eye(n)
        A_d = I + dt * A
        B_d = dt * B
        return A_d, B_d

    def _build_costs(self):
        n = self.A_d.shape[0]
        m = self.B_d.shape[1]
        Q = np.zeros((n, n))
        # penalize position, yaw, velocities, actuator states
        Q[0, 0] = self.cfg.Q_pos
        Q[1, 1] = self.cfg.Q_pos
        Q[2, 2] = self.cfg.Q_yaw
        Q[3, 3] = self.cfg.Q_vel
        Q[4, 4] = self.cfg.Q_vel
        Q[5, 5] = self.cfg.Q_yaw
        Q[6, 6] = self.cfg.Q_act
        Q[7, 7] = self.cfg.Q_act
        R = np.eye(m) * self.cfg.R_control
        return Q, R

    def solve(self, global_traj, next_wp_idx, environment, cur_time, use_warm_start=True, current_state=None):
        """
        Compute first control action using finite-horizon LQR (Riccati) with model A_d, B_d.
        Returns (rudder_cmd, sail_cmd, success)
        """
        N = self.cfg.horizon
        dt = self.cfg.dt
        n = self.A_d.shape[0]
        m = self.B_d.shape[1]

        # Prepare reference trajectory (positions) for horizon
        traj = np.array(global_traj)
        # Build reference state sequence xr: for each k, xr = [px, py, yaw_ref, 0,0,0, 0,0]
        xr = np.zeros((n, N))
        for k in range(N):
            idx = (next_wp_idx + k) % len(traj)
            xr[0, k] = traj[idx, 0]
            xr[1, k] = traj[idx, 1]
            # yaw_ref left as 0 (we could compute heading to waypoint but leave to cost)

        # Initial state: map incoming 14-state vector to 8-state used here
        if current_state is not None and len(current_state) >= 14:
            x0_full = np.asarray(current_state[:14], dtype=float)
            x0 = np.zeros(n)
            x0[0] = x0_full[0]
            x0[1] = x0_full[1]
            x0[2] = x0_full[5]  # yaw
            x0[3] = x0_full[6]  # vx
            x0[4] = x0_full[7]  # vy
            x0[5] = x0_full[11] # yaw_rate
            x0[6] = x0_full[12] # rudder_angle
            x0[7] = x0_full[13] # sail_angle
        else:
            x0 = np.zeros(n)

        Q, R = self._build_costs()

        # If OSQP is available, formulate the QP and solve; otherwise fallback to LQR
        if OSQP_AVAILABLE:
            # Build prediction matrices: Sx and Su such that X = Sx x0 + Su U
            # X stacked contains x_1..x_N (n*N)
            A = self.A_d
            B = self.B_d
            n = A.shape[0]
            m = B.shape[1]

            Sx = np.zeros((n * N, n))
            Su = np.zeros((n * N, m * N))
            for k in range(1, N + 1):
                A_k = np.linalg.matrix_power(A, k)
                Sx[(k - 1) * n:k * n, :] = A_k
                for j in range(k):
                    A_k_j = np.linalg.matrix_power(A, k - 1 - j)
                    Su[(k - 1) * n:k * n, j * m:(j + 1) * m] = A_k_j @ B

            # Build Qbar and Rbar
            Qbar = sparse.kron(sparse.eye(N), sparse.csc_matrix(Q))
            Rbar = sparse.kron(sparse.eye(N), sparse.csc_matrix(R))

            # Flatten reference xr into Xref (n*N)
            Xref = xr.flatten('F')  # column-major stacking

            # Quadratic cost: 0.5 U'HU + q'U
            # H = Su' Qbar Su + Rbar
            Su_sparse = sparse.csc_matrix(Su)
            H = Su_sparse.T.dot(Qbar.dot(Su_sparse)) + Rbar
            # linear term: q = Su' Qbar (Sx x0 - Xref)
            x0_stack = Sx.dot(x0)
            q = Su_sparse.T.dot(Qbar.dot(x0_stack - Xref))

            # Constraints: simple box constraints on U
            umin = np.kron(np.ones(N), np.array([-self.cfg.rudder_limit, -self.cfg.sail_limit]))
            umax = np.kron(np.ones(N), np.array([self.cfg.rudder_limit, self.cfg.sail_limit]))

            # OSQP requires H to be csc and symmetric
            P = (H + H.T) * 0.5
            q = q

            # Build OSQP problem
            if self.osqp_solver is None:
                prob = osqp.OSQP()
                prob.setup(P=P, q=q, A=sparse.eye(m * N, format='csc'), l=umin, u=umax, verbose=False)
                self.osqp_solver = prob
            else:
                # update q only (x0 changed)
                try:
                    self.osqp_solver.update(q=q)
                except Exception:
                    # recreate solver if update fails
                    prob = osqp.OSQP()
                    prob.setup(P=P, q=q, A=sparse.eye(m * N, format='csc'), l=umin, u=umax, verbose=False)
                    self.osqp_solver = prob

            res = self.osqp_solver.solve()
            if res.info.status_val != osqp.constant('OSQP_SOLVED'):
                # fallback to LQR if OSQP failed
                return self._fallback_lqr(global_traj, next_wp_idx, environment, cur_time, use_warm_start, current_state)

            U_opt = np.array(res.x).reshape(m, N, order='F')
            rudder_cmd = float(U_opt[0, 0])
            sail_cmd = float(U_opt[1, 0])
            return rudder_cmd, sail_cmd, True
        else:
            # OSQP not available: fallback to original finite-horizon LQR
            return self._fallback_lqr(global_traj, next_wp_idx, environment, cur_time, use_warm_start, current_state)

    def _fallback_lqr(self, global_traj, next_wp_idx, environment, cur_time, use_warm_start, current_state):
        # Original LQR implementation preserved as fallback
        N = self.cfg.horizon
        n = self.A_d.shape[0]
        m = self.B_d.shape[1]
        # Prepare xr same as in solve
        traj = np.array(global_traj)
        xr = np.zeros((n, N))
        for k in range(N):
            idx = (next_wp_idx + k) % len(traj)
            xr[0, k] = traj[idx, 0]
            xr[1, k] = traj[idx, 1]

        if current_state is not None and len(current_state) >= 14:
            x0_full = np.asarray(current_state[:14], dtype=float)
            x0 = np.zeros(n)
            x0[0] = x0_full[0]
            x0[1] = x0_full[1]
            x0[2] = x0_full[5]
            x0[3] = x0_full[6]
            x0[4] = x0_full[7]
            x0[5] = x0_full[11]
            x0[6] = x0_full[12]
            x0[7] = x0_full[13]
        else:
            x0 = np.zeros(n)

        Q, R = self._build_costs()
        S_next = Q.copy()
        Ks = [np.zeros((m, n)) for _ in range(N)]
        for k in reversed(range(N)):
            A = self.A_d
            B = self.B_d
            BT_S_B = B.T @ S_next @ B
            inv_term = np.linalg.inv(R + BT_S_B)
            K = inv_term @ (B.T @ S_next @ A)
            Ks[k] = K
            S_k = Q + A.T @ S_next @ A - A.T @ S_next @ B @ K
            S_next = S_k

        x = x0.copy()
        u_seq = np.zeros((m, N))
        for k in range(N):
            x_ref = xr[:, k]
            K = Ks[k]
            u = -K @ (x - x_ref)
            u[0] = np.clip(u[0], -self.cfg.rudder_limit, self.cfg.rudder_limit)
            u[1] = np.clip(u[1], -self.cfg.sail_limit, self.cfg.sail_limit)
            u_seq[:, k] = u
            x = self.A_d @ x + self.B_d @ u

        return float(u_seq[0, 0]), float(u_seq[1, 0]), True


# Quick smoke test when run as script
if __name__ == '__main__':
    cfg = LinearMPCConfig()
    mpc = LinearMPCFromYAML(cfg)
    # simple circular traj
    n_wp = 20
    angles = np.linspace(0, 2*np.pi, n_wp, endpoint=False)
    traj = np.column_stack([10*np.cos(angles), 10*np.sin(angles)])
    from collections import namedtuple
    TrueWind = namedtuple('TrueWind', ['x', 'y'])
    Wave = namedtuple('Wave', ['length', 'direction', 'amplitude'])
    wind = TrueWind(5.0, 0.0)
    wave = Wave(1.0, 0.0, 0.0)
    env = [0.0, 0.0, wind, wave, []]
    x0 = np.zeros(14)
    x0[6] = 1.0
    rudder, sail, ok = mpc.solve(traj, 0, env, 0.0, False, x0)
    print('ok', ok, 'rudder', rudder, 'sail', sail)
