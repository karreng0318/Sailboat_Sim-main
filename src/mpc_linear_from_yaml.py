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


@dataclass
class LinearMPCConfig:
    horizon: int = 50
    dt: float = 0.1
    Q_pos: float = 20.0  # position weight
    Q_yaw: float = 1000
    Q_vel: float = 1000
    Q_act: float = 1000
    R_control: float = 1000
    W_no_go_zone: float = 50.0  # Weight for no-go zone penalty
    no_go_zone_angle: float = math.pi*10 / 180 # ±10 degrees no-go zone around wind direction
    rudder_limit: float = math.pi/3
    sail_limit: float = math.pi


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
        cost = 0
        for k in range(N):
            # State tracking cost
            state_error = X[:, k+1] - Xref[:, k]
            cost += ca.mtimes([state_error.T, Q, state_error])
            # Control effort cost
            cost += ca.mtimes([U[:, k].T, R, U[:, k]])
            
            # No-go zone cost: penalize heading into the wind
            # Compute angle difference between boat yaw and wind direction
            yaw = X[2, k+1]  # Boat heading at step k+1
            angle_diff = ca.fmod(yaw - wind_dir + ca.pi, 2*ca.pi) - ca.pi  # Normalize to [-pi, pi]
            
            # Gaussian-like penalty that peaks when heading directly into wind
            # and decays outside the no-go zone
            no_go_angle = self.cfg.no_go_zone_angle
            
            # Use smooth cost function: exponential penalty when within no-go zone
            penalty = ca.exp(-((ca.fabs(angle_diff) )**2) / (2 * no_go_angle**2))
            #cost += self.cfg.W_no_go_zone * penalty
            penalty = ca.exp(-((ca.fabs(angle_diff) - np.pi)**2) / (2 * no_go_angle**2))
            cost += self.cfg.W_no_go_zone * penalty
        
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

    def solve(self, global_traj, next_wp_idx, environment, cur_time, use_warm_start=True, current_state=None):
        """
        Compute first control action using CasADi MPC solver with model A_d, B_d.
        Returns (rudder_cmd, sail_cmd, success, yaw)
        """
        N = self.cfg.horizon
        dt = self.cfg.dt
        n = self.A_d.shape[0]
        m = self.B_d.shape[1]
        
        # Extract wind direction from environment
        try:
            if environment[TRUE_WIND] is not None:
                wind = environment[TRUE_WIND]
                # Wind direction is where wind comes FROM (meteorological convention)
                self.wind_direction = wind.direction
            else:
                self.wind_direction = 0.0
        except:
            self.wind_direction = 0.0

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
        # Use CasADi MPC solver if available
        if CASADI_AVAILABLE and self.opti is not None:
            try:
                # Set parameter values
                self.opti.set_value(self.opti_vars['X0'], x0.reshape(-1, 1))
                self.opti.set_value(self.opti_vars['Xref'], xr)
                self.opti.set_value(self.opti_vars['wind_dir'], self.wind_direction)
                
                # Solve
                sol = self.opti.solve()
                
                # Extract first control action
                U_opt = sol.value(self.opti_vars['U'])
                rudder_cmd = float(U_opt[0, 0])
                sail_cmd = float(U_opt[1, 0])
                
                return rudder_cmd, sail_cmd, True, x0[2]
                
            except Exception as e:
                # If solver fails, fallback to LQR
                print(f"CasADi MPC solver failed: {e}, falling back to LQR")
                return self._fallback_lqr(global_traj, next_wp_idx, environment, cur_time, use_warm_start, current_state)
        else:
            # CasADi not available: fallback to finite-horizon LQR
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

        return float(u_seq[0, 0]), float(u_seq[1, 0]), True , x0[2]  # also return yaw for logging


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
