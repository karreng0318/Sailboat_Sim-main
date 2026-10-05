"""
Simple linear MPC built from physical parameters in sim_params_config.yaml.
This module derives a discrete-time linear model A_d, B_d from the simulation
parameters (imported from `simulation.py`) and implements a finite-horizon MPC
controller using CasADi Opti stack to produce a control action (rudder, sail).

State used (n=8): [px, py, yaw, vx, vy, yaw_rate, rudder_angle, sail_angle]
Control (m=2): desired rudder_cmd, desired sail_cmd (actuator first-order dynamics
are included in the state equations).

Author: GitHub Copilot (agent)
"""

from dataclasses import dataclass
import numpy as np
import math

CHOOSE_CASADI_MPC = False

from simulation import TRUE_WIND
try:
    import casadi as ca
    CASADI_AVAILABLE = True
except ImportError:
    CASADI_AVAILABLE = False
    print("Warning: CasADi not available. MPC will use fallback LQR method.")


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


def _wrap_pi(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _align_angle_near(angle: float, anchor: float) -> float:
    """
    Return ``angle`` shifted by ±2π so it stays closest to ``anchor``.
    This keeps yaw references continuous across the MPC horizon.
    """
    return float(anchor) + _wrap_pi(float(angle) - float(anchor))


def _polyline_edge_lengths(traj_xy: np.ndarray, closed: bool) -> np.ndarray:
    traj_xy = np.asarray(traj_xy, dtype=float)
    n = traj_xy.shape[0]
    if n < 2:
        return np.zeros(0, dtype=float)
    n_seg = n if closed else n - 1
    lens = np.zeros(n_seg, dtype=float)
    for si in range(n_seg):
        sj = (si + 1) % n if closed else si + 1
        dx = float(traj_xy[sj, 0] - traj_xy[si, 0])
        dy = float(traj_xy[sj, 1] - traj_xy[si, 1])
        lens[si] = math.hypot(dx, dy)
    return lens


def _point_at_arc_length(traj_xy: np.ndarray, lens: np.ndarray, s: float, closed: bool):
    traj_xy = np.asarray(traj_xy, dtype=float)
    n = traj_xy.shape[0]
    n_seg = len(lens)
    perim = float(np.sum(lens))
    if perim < 1e-9:
        return float(traj_xy[0, 0]), float(traj_xy[0, 1])
    cum_starts = np.concatenate([[0.0], np.cumsum(lens[:-1])])
    if closed:
        s = float(s) % perim
    else:
        s = float(min(max(0.0, s), perim))
    for si in range(n_seg):
        seg_start = float(cum_starts[si])
        seg_end = seg_start + float(lens[si])
        if s <= seg_end + 1e-9:
            u = (s - seg_start) / lens[si] if lens[si] > 1e-12 else 0.0
            u = max(0.0, min(1.0, u))
            ax, ay = float(traj_xy[si, 0]), float(traj_xy[si, 1])
            sj = (si + 1) % n if closed else si + 1
            bx, by = float(traj_xy[sj, 0]), float(traj_xy[sj, 1])
            return ax + u * (bx - ax), ay + u * (by - ay)
    sj = n - 1
    return float(traj_xy[sj, 0]), float(traj_xy[sj, 1])


def _tangent_heading_at_arc_length(
    traj_xy: np.ndarray, lens: np.ndarray, s: float, closed: bool, ds: float = 2.0
) -> float:
    x0, y0 = _point_at_arc_length(traj_xy, lens, s, closed)
    x1, y1 = _point_at_arc_length(traj_xy, lens, s + float(ds), closed)
    return math.atan2(float(y1) - float(y0), float(x1) - float(x0))


def _project_point_on_polyline(traj_xy: np.ndarray, px: float, py: float, closed: bool) -> float:
    """Return arc length ``s`` of the closest point on ``traj_xy`` to ``(px, py)``."""
    traj_xy = np.asarray(traj_xy, dtype=float)
    n = traj_xy.shape[0]
    lens = _polyline_edge_lengths(traj_xy, closed)
    if lens.size == 0:
        return 0.0
    cum_starts = np.concatenate([[0.0], np.cumsum(lens[:-1])])
    best_d2 = float("inf")
    best_s = 0.0
    n_seg = len(lens)
    for si in range(n_seg):
        ax, ay = float(traj_xy[si, 0]), float(traj_xy[si, 1])
        sj = (si + 1) % n if closed else si + 1
        bx, by = float(traj_xy[sj, 0]), float(traj_xy[sj, 1])
        abx, aby = bx - ax, by - ay
        apx, apy = px - ax, py - ay
        denom = abx * abx + aby * aby
        if denom < 1e-18:
            u = 0.0
        else:
            u = max(0.0, min(1.0, (apx * abx + apy * aby) / denom))
        qx = ax + u * abx
        qy = ay + u * aby
        d2 = (px - qx) ** 2 + (py - qy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_s = float(cum_starts[si] + u * lens[si])
    return best_s


@dataclass
class LinearMPCConfig:
    horizon: int = 50
    dt: float = 0.1
    Q_pos: float = 40.0  # position weight
    Q_yaw: float = 1000.0
    Q_vel: float = 1000.0
    Q_act: float = 1000.0
    R_control: float = 1000.0
    # Penalize ||u_k - u_{k-1}||^2 (reduces rudder/sail chatter). Set 0 to disable.
    R_delta: float = 0.0
    W_no_go_zone: float = 50.0  # Weight for no-go zone penalty (origin/main)
    no_go_zone_angle: float = math.pi*10 / 180 # ±10 degrees no-go zone around wind direction
    rudder_limit: float = math.pi/3
    sail_limit: float = math.pi
    # ``waypoint``: origin/main — index ``next_wp+k`` along dense traj, yaw/vel/act ref = 0.
    # ``arclength``: arc-length horizon on closed loops; set Q_vel/Q_act carefully.
    reference_mode: str = "waypoint"


class LinearMPCFromYAML:
    def __init__(self, cfg: LinearMPCConfig = None):
        self.cfg = cfg if cfg is not None else LinearMPCConfig()
        # Build linear model A_d, B_d from YAML/physics
        self.A_d, self.B_d = self._build_discrete_model(self.cfg.dt)
        # Build CasADi Opti solver
        self.opti = None
        self.opti_vars = None
        self.wind_direction = 0.0  # Store current wind direction
        if CASADI_AVAILABLE:
            self._build_casadi_solver()

    def _extract_state_vector(self, current_state, n: int) -> np.ndarray:
        x0 = np.zeros(n)
        if current_state is not None and len(current_state) >= 14:
            x0_full = np.asarray(current_state[:14], dtype=float)
            x0[0] = x0_full[0]
            x0[1] = x0_full[1]
            yaw_raw = float(x0_full[5])
            x0[2] = _wrap_pi(yaw_raw) if self.cfg.reference_mode == "arclength" else yaw_raw
            x0[3] = x0_full[6]
            x0[4] = x0_full[7]
            x0[5] = x0_full[11]
            x0[6] = x0_full[12]
            x0[7] = x0_full[13]
        return x0

    def _build_reference_waypoint(self, traj: np.ndarray, next_wp_idx: int, n: int, N: int) -> np.ndarray:
        """Origin/main reference: positions only; yaw/vel/actuator refs stay zero."""
        traj = np.asarray(traj, dtype=float)
        xr = np.zeros((n, N))
        for k in range(N):
            idx = (int(next_wp_idx) + k) % len(traj)
            xr[0, k] = traj[idx, 0]
            xr[1, k] = traj[idx, 1]
        return xr

    def _build_reference_states(self, traj, next_wp_idx: int, n: int, N: int, yaw_anchor: float) -> np.ndarray:
        xr = np.zeros((n, N))
        yaw_ref_prev = float(yaw_anchor)
        for k in range(N):
            idx = (next_wp_idx + k) % len(traj)
            idx_n = (idx + 1) % len(traj)
            xr[0, k] = traj[idx, 0]
            xr[1, k] = traj[idx, 1]
            yaw_ref_raw = math.atan2(
                float(traj[idx_n, 1]) - float(traj[idx, 1]),
                float(traj[idx_n, 0]) - float(traj[idx, 0]),
            )
            yaw_ref_prev = _align_angle_near(yaw_ref_raw, yaw_ref_prev)
            xr[2, k] = yaw_ref_prev
        return xr

    def _build_reference_states_along_path(
        self,
        traj: np.ndarray,
        s_start: float,
        n: int,
        N: int,
        ds: float,
        yaw_anchor: float,
        closed: bool,
        speed_hint: float | None = None,
        act_rudder: float = 0.0,
        act_sail: float = 0.0,
    ) -> np.ndarray:
        """Reference states sampled along polyline arc length (matches guidance lookahead)."""
        traj = np.asarray(traj, dtype=float)
        lens = _polyline_edge_lengths(traj, closed)
        xr = np.zeros((n, N))
        yaw_ref_prev = float(yaw_anchor)
        spd = max(0.0, float(speed_hint or 0.0))
        for k in range(N):
            s_k = float(s_start) + float(k) * float(ds)
            xr[0, k], xr[1, k] = _point_at_arc_length(traj, lens, s_k, closed)
            yaw_ref_raw = _tangent_heading_at_arc_length(traj, lens, s_k, closed)
            yaw_ref_prev = _align_angle_near(yaw_ref_raw, yaw_ref_prev)
            xr[2, k] = yaw_ref_prev
            # Global-frame speed along path tangent (so Q_vel does not pull toward zero motion).
            xr[3, k] = spd * math.cos(yaw_ref_prev)
            xr[4, k] = spd * math.sin(yaw_ref_prev)
            xr[6, k] = float(act_rudder)
            xr[7, k] = float(act_sail)
        return xr

    def _make_reference_states(
        self,
        traj: np.ndarray,
        next_wp_idx: int,
        n: int,
        N: int,
        yaw_anchor: float,
        s_path_start: float | None = None,
        path_closed: bool = False,
        speed_hint: float | None = None,
        px: float | None = None,
        py: float | None = None,
        act_rudder: float = 0.0,
        act_sail: float = 0.0,
    ) -> np.ndarray:
        """
        Build the MPC reference horizon along path arc length.

        Each step advances ``speed_hint * dt`` metres (not one waypoint index per step).
        """
        traj = np.asarray(traj, dtype=float)
        if s_path_start is None and px is not None and py is not None:
            s_path_start = _project_point_on_polyline(traj, float(px), float(py), path_closed)
        if s_path_start is None:
            lens = _polyline_edge_lengths(traj, path_closed)
            cum = np.concatenate([[0.0], np.cumsum(lens[:-1])]) if lens.size else np.array([0.0])
            idx = int(next_wp_idx) % max(1, len(traj))
            seg = min(idx, len(cum) - 1)
            s_path_start = float(cum[seg])
        ds = max(0.3, float(speed_hint or 1.0) * float(self.cfg.dt))
        return self._build_reference_states_along_path(
            traj, float(s_path_start), n, N, ds, yaw_anchor, path_closed,
            speed_hint=speed_hint, act_rudder=act_rudder, act_sail=act_sail,
        )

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

    def _build_R_delta(self):
        m = self.B_d.shape[1]
        if self.cfg.R_delta <= 0.0:
            return None
        return np.eye(m) * float(self.cfg.R_delta)

    def _build_casadi_solver(self):
        """Build CasADi Opti stack solver for MPC"""
        if not CASADI_AVAILABLE:
            return
        
        N = self.cfg.horizon
        n = self.A_d.shape[0]
        m = self.B_d.shape[1]
        
        # Create optimization problem
        opti = ca.Opti()
        
        # Decision variables
        X = opti.variable(n, N+1)  # State trajectory
        U = opti.variable(m, N)    # Control trajectory
        
        # Parameters (will be set at each solve)
        X0 = opti.parameter(n, 1)      # Initial state
        Xref = opti.parameter(n, N)    # Reference trajectory
        wind_dir = opti.parameter()    # Wind direction parameter
        
        # Cost function
        Q, R = self._build_costs()
        R_delta = self._build_R_delta()
        use_arclength = self.cfg.reference_mode == "arclength"
        cost = 0
        for k in range(N):
            if use_arclength:
                err = X[:, k + 1] - Xref[:, k]
                yaw_err = ca.fmod(err[2] + ca.pi, 2 * ca.pi) - ca.pi
                state_error = ca.vertcat(
                    err[0], err[1], yaw_err, err[3], err[4], err[5], err[6], err[7]
                )
            else:
                # origin/main: position tracking; yaw/vel/act refs in Xref are zero
                state_error = X[:, k + 1] - Xref[:, k]
            cost += ca.mtimes([state_error.T, Q, state_error])
            cost += ca.mtimes([U[:, k].T, R, U[:, k]])

            if self.cfg.W_no_go_zone > 1e-12:
                yaw = X[2, k + 1]
                angle_diff = ca.fmod(yaw - wind_dir + ca.pi, 2 * ca.pi) - ca.pi
                no_go_angle = self.cfg.no_go_zone_angle
                if use_arclength:
                    penalty = ca.exp(-((ca.fabs(angle_diff)) ** 2) / (2 * no_go_angle ** 2))
                else:
                    # origin/main: peak penalty near downwind (|angle_diff| ≈ pi)
                    penalty = ca.exp(
                        -((ca.fabs(angle_diff) - np.pi) ** 2) / (2 * no_go_angle ** 2)
                    )
                cost += self.cfg.W_no_go_zone * penalty

        if R_delta is not None:
            R_d_ca = ca.DM(R_delta)
            u_prev = ca.vertcat(X0[6], X0[7])
            du0 = U[:, 0] - u_prev
            cost += ca.mtimes([du0.T, R_d_ca, du0])
            for k in range(1, N):
                du = U[:, k] - U[:, k - 1]
                cost += ca.mtimes([du.T, R_d_ca, du])

        opti.minimize(cost) 
        
        # Dynamics constraints
        opti.subject_to(X[:, 0] == X0)
        A_ca = ca.DM(self.A_d)
        B_ca = ca.DM(self.B_d)
        for k in range(N):
            opti.subject_to(X[:, k+1] == ca.mtimes(A_ca, X[:, k]) + ca.mtimes(B_ca, U[:, k]))
        
        # Control constraints
        for k in range(N):
            opti.subject_to(opti.bounded(-self.cfg.rudder_limit, U[0, k], self.cfg.rudder_limit))
            opti.subject_to(opti.bounded(-self.cfg.sail_limit, U[1, k], self.cfg.sail_limit))
        
        # Solver options
        opts = {
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.max_iter': 100,
            'ipopt.tol': 1e-4,
            'ipopt.acceptable_tol': 1e-3
        }
        opti.solver('ipopt', opts)
        
        # Store for later use
        self.opti = opti
        self.opti_vars = {'X': X, 'U': U, 'X0': X0, 'Xref': Xref, 'wind_dir': wind_dir}

    def xref_from_state_traj(
        self,
        state_traj,
        *,
        yaw_anchor: float,
        act_rudder: float = 0.0,
        act_sail: float = 0.0,
        n_horizon=None,
        xy_only: bool = False,
    ):
        """
        Build MPC reference ``xr`` shape ``(n, N)`` from short state traj.

        ``state_traj`` columns ``[x, y, yaw, v_surge, yaw_rate]``, shape ``(T, 5)``.
        Knots are interpolated onto the MPC horizon. Surge -> global vx, vy.

        If ``xy_only``, only position refs are filled (matches table waypoint MPC).
        """
        import math as _math
        knots = np.asarray(state_traj, dtype=float)
        if knots.ndim != 2 or knots.shape[1] < 5 or knots.shape[0] < 1:
            raise ValueError("state_traj must have shape (T, 5) with T>=1")
        N = int(self.cfg.horizon if n_horizon is None else n_horizon)
        n = self.A_d.shape[0]
        T = int(knots.shape[0])
        xr = np.zeros((n, N), dtype=float)
        yaw_prev = float(yaw_anchor)
        for k in range(N):
            u = 0.0 if T == 1 else (float(k) / float(max(N - 1, 1))) * float(T - 1)
            i0 = int(_math.floor(u))
            i1 = min(i0 + 1, T - 1)
            a = float(u - i0)
            p0, p1 = knots[i0], knots[i1]
            x = (1.0 - a) * p0[0] + a * p1[0]
            y = (1.0 - a) * p0[1] + a * p1[1]
            yaw_raw = (1.0 - a) * p0[2] + a * p1[2]
            if abs(p1[0] - p0[0]) + abs(p1[1] - p0[1]) > 1e-9:
                yaw_raw = _math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            yaw_prev = _align_angle_near(float(yaw_raw), yaw_prev)
            v_surge = max(0.0, (1.0 - a) * float(p0[3]) + a * float(p1[3]))
            r_yaw = (1.0 - a) * float(p0[4]) + a * float(p1[4])
            xr[0, k] = x
            xr[1, k] = y
            if not xy_only:
                xr[2, k] = yaw_prev
                xr[3, k] = v_surge * _math.cos(yaw_prev)
                xr[4, k] = v_surge * _math.sin(yaw_prev)
                xr[5, k] = r_yaw
                xr[6, k] = float(act_rudder)
                xr[7, k] = float(act_sail)
        return xr

    def _set_wind_from_environment(self, environment) -> None:
        try:
            if environment[TRUE_WIND] is not None:
                self.wind_direction = environment[TRUE_WIND].direction
            else:
                self.wind_direction = 0.0
        except Exception:
            self.wind_direction = 0.0

    def _solve_with_xref(self, x0, xr):
        """Solve CasADi MPC (or LQR fallback) given prepared ``xr`` (n, N)."""
        if CASADI_AVAILABLE and CHOOSE_CASADI_MPC and self.opti is not None:
            try:
                self.opti.set_value(self.opti_vars["X0"], x0.reshape(-1, 1))
                self.opti.set_value(self.opti_vars["Xref"], xr)
                self.opti.set_value(self.opti_vars["wind_dir"], self.wind_direction)
                sol = self.opti.solve()
                U_opt = sol.value(self.opti_vars["U"])
                return float(U_opt[0, 0]), float(U_opt[1, 0]), True, float(x0[2])
            except Exception as e:
                print(f"CasADi MPC solver failed: {e}, falling back to LQR")
        return self._fallback_lqr_xref(x0, xr)

    def _fallback_lqr_xref(self, x0, xr):
        N = self.cfg.horizon
        n = self.A_d.shape[0]
        m = self.B_d.shape[1]
        Q, R = self._build_costs()
        S_next = Q.copy()
        Ks = [np.zeros((m, n)) for _ in range(N)]
        for k in reversed(range(N)):
            A = self.A_d
            B = self.B_d
            inv_term = np.linalg.inv(R + B.T @ S_next @ B)
            K = inv_term @ (B.T @ S_next @ A)
            Ks[k] = K
            S_next = Q + A.T @ S_next @ A - A.T @ S_next @ B @ K
        x = x0.copy()
        u_seq = np.zeros((m, N))
        wrap_yaw = self.cfg.reference_mode == "arclength"
        for k in range(N):
            err = x - xr[:, k]
            if wrap_yaw:
                err[2] = _wrap_pi(err[2])
            u = -Ks[k] @ err
            u[0] = np.clip(u[0], -self.cfg.rudder_limit, self.cfg.rudder_limit)
            u[1] = np.clip(u[1], -self.cfg.sail_limit, self.cfg.sail_limit)
            u_seq[:, k] = u
            x = self.A_d @ x + self.B_d @ u
        return float(u_seq[0, 0]), float(u_seq[1, 0]), True, float(x0[2])

    def solve_state_traj(self, state_traj, environment, current_state=None, xy_only: bool = False):
        """
        Track explicit local state trajectory ``(T, 5)`` =
        ``[x, y, yaw, v_surge, yaw_rate]``.

        ``xy_only=True`` matches table waypoint MPC (position refs only).
        Prefer ``reference_mode='arclength'`` when using full state refs.
        """
        n = self.A_d.shape[0]
        self._set_wind_from_environment(environment)
        x0 = self._extract_state_vector(current_state, n)
        xr = self.xref_from_state_traj(
            state_traj,
            yaw_anchor=float(x0[2]),
            act_rudder=float(x0[6]),
            act_sail=float(x0[7]),
            xy_only=bool(xy_only),
        )
        return self._solve_with_xref(x0, xr)

    def solve(
        self,
        global_traj,
        next_wp_idx,
        environment,
        cur_time,
        use_warm_start=True,
        current_state=None,
        s_path_start=None,
        path_closed=False,
        speed_hint=None,
    ):
        """
        Compute first control action using CasADi MPC solver with model A_d, B_d.
        Returns (rudder_cmd, sail_cmd, success, yaw)

        When ``s_path_start`` is set, the horizon reference follows arc length along
        ``global_traj`` (consistent with polyline guidance in ``run.simulate``).
        """
        N = self.cfg.horizon
        n = self.A_d.shape[0]
        self._set_wind_from_environment(environment)
        x0 = self._extract_state_vector(current_state, n)
        traj = np.asarray(global_traj, dtype=float)
        if self.cfg.reference_mode == "arclength":
            xr = self._make_reference_states(
                traj, next_wp_idx, n, N, x0[2], s_path_start, path_closed, speed_hint,
                px=x0[0], py=x0[1], act_rudder=x0[6], act_sail=x0[7],
            )
        else:
            xr = self._build_reference_waypoint(traj, next_wp_idx, n, N)
        return self._solve_with_xref(x0, xr)

    def _fallback_lqr(
        self, global_traj, next_wp_idx, environment, cur_time, use_warm_start, current_state,
        s_path_start=None, path_closed=False, speed_hint=None,
    ):
        # Original LQR implementation preserved as fallback
        N = self.cfg.horizon
        n = self.A_d.shape[0]
        m = self.B_d.shape[1]
        x0 = self._extract_state_vector(current_state, n)
        traj = np.asarray(global_traj, dtype=float)
        if self.cfg.reference_mode == "arclength":
            xr = self._make_reference_states(
                traj, next_wp_idx, n, N, x0[2], s_path_start, path_closed, speed_hint,
                px=x0[0], py=x0[1], act_rudder=x0[6], act_sail=x0[7],
            )
        else:
            xr = self._build_reference_waypoint(traj, next_wp_idx, n, N)

        return self._fallback_lqr_xref(x0, xr)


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
