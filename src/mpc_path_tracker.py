"""
MPC-based path tracking controller for sailboat.

Takes current boat state, global trajectory, and next waypoint index.
Uses boat dynamics from simulation.py to minimize cost tracking next N waypoints.
Returns optimal rudder and sail angle commands.

Cost function:
  - Minimize deviation from global trajectory
  - Minimize heading error from reference
  - Penalize actuator changes (smooth control)
  - Prevent stall (maintain minimum speed)
  - Avoid obstacles
  - Track boat through waypoints

Author: Sailboat Simulation Team
"""

import sys
import numpy as np
import casadi as ca
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import os
import yaml

# Ensure we can import from src directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import simulation constants and helpers
from simulation import (
    # Constants
    BOAT_LENGTH, MASS, HULL_SPEED, LATERAL_AREA, WATERLINE_AREA, HEIGHT_BOUYANCY,
    GEOMETRICAL_MOI_X, GEOMETRICAL_MOI_Y, MOI_X, MOI_Y, MOI_Z,
    DISTANCE_COG_RUDDER, DISTANCE_COG_SAIL_PRESSURE_POINT, DISTANCE_COG_KEEL_PRESSURE_POINT,
    DISTANCE_MAST_SAIL_PRESSURE_POINT, DISTANCE_COG_KEEL_MIDDLE,
    SAIL_LENGTH, SAIL_HEIGHT, SAIL_AREA, SAIL_STRETCHING, SAIL_PRESSURE_POINT_HEIGHT,
    KEEL_LENGTH, KEEL_HEIGHT, KEEL_STRETCHING,
    RUDDER_BLADE_AREA, RUDDER_STRETCHING,
    ALONG_DAMPING, TRANSVERSE_DAMPING, DAMPING_Z, YAW_TIMECONSTANT, PITCH_DAMPING, ROLL_DAMPING,
    WATER_DENSITY, WATER_VISCOSITY, AIR_VISCOSITY, AIR_DENSITY, GRAVITY,
    # Invariants
    WAVE_IMPEDANCE_INVARIANT, HYDROSTATIC_EFF_X, HYDROSTATIC_EFF_Y, HYDROSTATIC_INVARIANT_Z,
    GRAVITY_FORCE, DAMPING_INVARIANT_X, DAMPING_INVARIANT_Y, DAMPING_INVARIANT_Z,
    DAMPING_INVARIANT_YAW, DAMPING_INVARIANT_PITCH, DAMPING_INVARIANT_ROLL,
    # State/env indices
    POS_X, POS_Y, POS_Z, ROLL, PITCH, YAW, VEL_X, VEL_Y, VEL_Z, ROLL_RATE, PITCH_RATE, YAW_RATE,
    SAIL_ANGLE, RUDDER_ANGLE, TRUE_WIND, WAVE, OBSTACLES,
    # Namedtuples
    TrueWind, ApparentWind, Wave, WaveVector, WaveInfluence, RudderForce, LateralForce, SailForce, HydrostaticForce,
    # Helper functions (non-CasADi)
    calculate_apparent_wind, calculate_sail_force, calculate_lateral_force,
    calculate_rudder_force, calculate_wave_impedance, calculate_wave_influence,
    calculate_hydrostatic_force, calculate_damping,
)

# ============================================================================
# MPC Configuration
# ============================================================================

@dataclass
class MPCConfig:
    """MPC configuration parameters."""
    horizon: int = 100  # prediction horizon (steps)
    dt: float = 0.1  # timestep (seconds)
    
    # Cost function weights
    w_position: float = 100000.0  # position tracking to global trajectory
    w_heading: float = 0.0  # heading tracking to desired heading
    w_heading_terminal: float = 0.0  # heading to terminal point
    w_rudder_rate: float = 0.0  # rudder smoothness
    w_sail_rate: float = 0.0  # sail smoothness
    w_stall: float = 0  # prevent stall (low speed)
    w_obstacle: float = 0.0  # obstacle avoidance
    w_rudder: float = 1000.0  # rudder angle minimization
    w_sail: float = 1000.0  # sail angle minimization
    w_terminal: float = 1000.0  # terminal cost weight
    
    # Look-ahead for heading reference
    lookahead_steps: int = 10  # number of waypoint steps ahead for heading reference
    # Maximum allowed change in rudder between consecutive control steps (rad)
    max_delta_rudder: float = np.pi / 3600  # ~10 degrees per timestep
    # Maximum allowed change in sail between consecutive control steps (rad)
    max_delta_sail: float = np.pi / 3600  # ~10 degrees per timestep
    
    # Constraints / limits
    rudder_limit: float = np.pi / 3  # ±60 degrees max rudder angle
    sail_limit: float = np.pi * 180 / 180  # ±180 degrees max sail angle
    min_speed: float = 0.5  # minimum boat speed (m/s)
    max_speed: float = 100.0  # maximum boat speed (m/s)
    
    # Solver options
    ipopt_print: int = 0  # 0: quiet, 1: minimal, >=5: verbose
    max_iter: int = 200
    tol: float = 1e-4


# ============================================================================
# Helper functions (angle utilities)
# ============================================================================

def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def angle_diff(ref: float, actual: float) -> float:
    """Shortest angle difference from actual to ref."""
    return wrap_angle(ref - actual)


# ============================================================================
# MPC Path Tracker Class
# ============================================================================

class MPCPathTracker:
    """
    MPC-based path tracking controller for sailboat.
    
    Minimizes deviation from global trajectory by optimizing rudder and sail angles
    over a prediction horizon using boat nonlinear dynamics.
    """
    
    def __init__(self, config: MPCConfig = None):
        """
        Initialize MPC path tracker.
        
        Args:
            config: MPCConfig object with horizon, weights, and constraints.
        """
        self.cfg = config if config is not None else MPCConfig()
        
        # Build the CasADi optimizer (symbolic problem setup)
        self._build_nlp()
        
        # Cache for warm-start
        self.X_prev = None  # previous state trajectory
        self.U_prev = None  # previous control trajectory
    
    def _build_nlp(self):
        """
        Build the NLP problem using CasADi.
        
        Decision variables:
          - X: state trajectory (nx, N+1)
          - U: control trajectory (nu, N)
        
        Constraints:
          - Dynamics: x_{k+1} = f(x_k, u_k)
          - Actuation bounds: |rudder| <= limit, |sail| <= limit
          - Speed bounds: min_speed <= speed <= max_speed
        
        Cost:
          - Position tracking
          - Heading tracking
          - Actuator smoothness
          - Stall prevention
          - Obstacle avoidance
        """
        
        N = self.cfg.horizon
        dt = self.cfg.dt
        
        # State and control dimensions
        nx = 14  # [pos_x, pos_y, pos_z, roll, pitch, yaw, vel_x, vel_y, vel_z, roll_rate, pitch_rate, yaw_rate, rudder, sail]
        nu = 2   # [rudder_angle_cmd, sail_angle_cmd]
        
        # ---- Decision variables ----
        X = ca.MX.sym('X', nx, N + 1)   # state trajectory
        U = ca.MX.sym('U', nu, N)       # control trajectory
        
        # ---- Parameters (set at solve time) ----
        x0 = ca.MX.sym('x0', nx)        # initial state
        trajectory_ref = ca.MX.sym('traj', 2, N)  # reference trajectory (x, y) for each step
        ref_heading = ca.MX.sym('ref_heading', 1)  # scalar heading reference (rad)
        terminal_point = ca.MX.sym('terminal', 2)  # terminal waypoint (goal point) [x, y]
        obstacles = ca.MX.sym('obs', 3, 10)  # up to 10 obstacles: [x, y, radius]
        n_obs = ca.MX.sym('n_obs', 1)  # number of obstacles
        wind = ca.MX.sym('wind', 2)  # [wind_x, wind_y]
        wave_params = ca.MX.sym('wave', 3)  # [length, direction, amplitude]
        current_time = ca.MX.sym('t', 1)  # current simulation time
        
        # ---- Build single-step dynamics ----
        f_dyn = self._build_dynamics()
        
        # ---- Build cost and constraints ----
        cost = 0.0
        constraints = []
        
        # Initial condition constraint
        constraints.append(X[:, 0] - x0)
        
        # Loop over prediction horizon
        for k in range(N):
            xk = X[:, k]
            uk = U[:, k]
            xk_next = X[:, k + 1]
            
            # ---- Dynamics constraint ----
            xk_next_pred = f_dyn(xk, uk, wind, wave_params, current_time + k * dt)
            constraints.append(xk_next - xk_next_pred)
            
            # ---- Extract state components ----
            pos_x_k = xk[0]
            pos_y_k = xk[1]
            yaw_k = xk[5]
            vel_x_k = xk[6]
            vel_y_k = xk[7]
            rudder_k = uk[0]
            sail_k = uk[1]
            
            speed_k = ca.sqrt(vel_x_k**2 + vel_y_k**2 + 1e-6)
            
            # ---- Cost: Penalize control deviations from boat's current values over all N steps ----
            # x0[12] is current rudder angle, x0[13] is current sail angle
            # uk[0] is rudder command, uk[1] is sail command
            cost += self.cfg.w_rudder * (uk[0])**2
            cost += self.cfg.w_sail * (uk[1] )**2

            
            # ---- Cost: Position tracking (minimize deviation from reference trajectory) ----
            ref_x_k = trajectory_ref[0, k]
            ref_y_k = trajectory_ref[1, k]
            cost += self.cfg.w_position * ((pos_x_k - ref_x_k)**2 + (pos_y_k - ref_y_k)**2)

            
            # ---- Cost: Heading tracking (penalize heading error) ----
            # Use scalar heading reference provided as a parameter (`ref_heading`)
            ref_heading_param = ref_heading[0]
            heading_err = angle_diff_ca(ref_heading_param, yaw_k)
            cost += self.cfg.w_heading * heading_err**2

            # ---- Cost: Terminal heading (penalize heading error to terminal/goal point) ----
            # Compute heading from current position to the terminal waypoint
            term_x = terminal_point[0]
            term_y = terminal_point[1]
            dx_term = term_x - pos_x_k
            dy_term = term_y - pos_y_k
            heading_ref_terminal = ca.atan2(dy_term, dx_term)
            heading_err_terminal = angle_diff_ca(heading_ref_terminal, yaw_k)
            cost += self.cfg.w_heading_terminal * heading_err_terminal**2
        
            # ---- Cost: Stall prevention (penalize low speeds) ----
            stall_penalty = ca.fmax(0, self.cfg.min_speed - speed_k)
            cost += self.cfg.w_stall * stall_penalty**2
            
            # ---- Actuation smoothness (penalize changes) ----
            if k > 0:
                uk_prev = U[:, k - 1]
                cost += self.cfg.w_rudder_rate * (uk[0] - uk_prev[0])**2
                cost += self.cfg.w_sail_rate * (uk[1] - uk_prev[1])**2
            
            # ---- Cost: Rudder angle minimization ----

            
            
            # ---- Constraints: Actuation limits ----
            constraints.append(ca.vertcat(
                rudder_k - self.cfg.rudder_limit,  # <= 0
                -rudder_k - self.cfg.rudder_limit,  # <= 0 (i.e., >= -limit)
                sail_k - self.cfg.sail_limit,  # <= 0
                -sail_k - self.cfg.sail_limit  # <= 0
            ))
            # ---- Constraints: Delta rudder limit (rate of change) ----
            # Limit the change in rudder command between successive steps to avoid aggressive commands.
            # For k==0, compare to the current rudder in x0; for k>0, compare to U[:, k-1].
            if k == 0:
                prev_rudder = x0[12]
            else:
                prev_rudder = U[0, k-1]
            constraints.append(ca.vertcat(
                uk[0] - prev_rudder - self.cfg.max_delta_rudder,  # <= 0
                prev_rudder - uk[0] - self.cfg.max_delta_rudder   # <= 0
            ))
            # ---- Constraints: Delta sail limit (rate of change) ----
            if k == 0:
                prev_sail = x0[13]
            else:
                prev_sail = U[1, k-1]
            constraints.append(ca.vertcat(
                uk[1] - prev_sail - self.cfg.max_delta_sail,
                prev_sail - uk[1] - self.cfg.max_delta_sail
            ))
            
            # ---- Constraints: Speed bounds ----
            constraints.append(ca.vertcat(
                speed_k - self.cfg.max_speed,  # <= 0
                self.cfg.min_speed - speed_k  # <= 0 (i.e., >= min)
            ))
        
        # ---- Collate constraints ----
        g = ca.vertcat(*constraints) if constraints else ca.MX.zeros(0, 1)

        # Store number of constraints for later when calling solver
        # Use int(...) to ensure a Python int (g.size1() is supported for MX)
        try:
            self.ng = int(g.size1())
        except Exception:
            # Fallback: evaluate a numeric size if size1 isn't available
            self.ng = 0
        
        # ---- Decision variables vector ----
        opt_vars = ca.vertcat(
            ca.reshape(X, -1, 1),
            ca.reshape(U, -1, 1)
        )
        
        # ---- Parameters vector ----
        params = ca.vertcat(
            x0,
            ca.reshape(trajectory_ref, -1, 1),
            ca.reshape(ref_heading, -1, 1),
            ca.reshape(terminal_point, -1, 1),
            ca.reshape(obstacles, -1, 1),
            n_obs,
            wind,
            wave_params,
            current_time
        )
        
        # ---- NLP ----
        nlp = {
            'x': opt_vars,
            'f': cost,
            'g': g,
            'p': params
        }
        
        # ---- Solver ----
        opts = {
            'ipopt.print_level': self.cfg.ipopt_print,
            'print_time': 0,
            'ipopt.max_iter': self.cfg.max_iter,
            'ipopt.tol': self.cfg.tol,
            'ipopt.acceptable_tol': self.cfg.tol * 10,
            'ipopt.acceptable_obj_change_tol': 1e-4,
        }
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

        # Store constraint expression and helper functions for debugging
        try:
            # create CasADi functions to evaluate constraints and their Jacobian
            self.g_sym = g
            self.g_func = ca.Function('g_func', [opt_vars, params], [g])
            Jg = ca.jacobian(g, opt_vars)
            self.Jg_func = ca.Function('Jg_func', [opt_vars, params], [Jg])
        except Exception:
            # If building these helper functions fails, continue without them
            self.g_sym = None
            self.g_func = None
            self.Jg_func = None
        
        # ---- Store info for later use ----
        self.nx = nx
        self.nu = nu
        self.N = N
        self.X_sym = X
        self.U_sym = U
        self.opt_vars = opt_vars
        self.params_sym = params
        self.f_dyn = f_dyn
    
    def _build_dynamics(self):
        """
        Build single-step dynamics function using boat model.
        
        Returns:
            CasADi function f_dyn(x, u, wind, wave_params, t) -> x_next
        """
        
        # Symbolic variables
        x = ca.MX.sym('x', 14)  # state
        u = ca.MX.sym('u', 2)   # control [rudder_cmd, sail_cmd]
        wind_vec = ca.MX.sym('wind', 2)  # [wind_x, wind_y]
        wave_params = ca.MX.sym('wave', 3)  # [length, dir, amplitude]
        t = ca.MX.sym('t', 1)  # time
        
        dt = self.cfg.dt
        
        # Extract state components
        pos_x = x[0]
        pos_y = x[1]
        pos_z = x[2]
        roll = x[3]
        pitch = x[4]
        yaw = x[5]
        vel_x = x[6]
        vel_y = x[7]
        vel_z = x[8]
        roll_rate = x[9]
        pitch_rate = x[10]
        yaw_rate = x[11]
        rudder_angle = x[12]
        sail_angle = x[13]
        
        # Control inputs (commands)
        rudder_cmd = u[0]
        sail_cmd = u[1]
        
        # Helper: wrap angle to [-pi, pi]
        def ca_wrap(angle):
            return ca.atan2(ca.sin(angle), ca.cos(angle))

        # Safe atan2 that returns 0 when both inputs are (near) zero to avoid NaNs
        def ca_safe_atan2(y, x, eps=1e-8):
            # use CasADi logical AND to combine boolean MX expressions
            cond = ca.logic_and(ca.fabs(x) < eps, ca.fabs(y) < eps)
            return ca.if_else(cond, 0.0, ca.atan2(y, x))
        
        # ---- Reconstruct TrueWind (as namedtuple-like access) ----
        wind_x = wind_vec[0]
        wind_y = wind_vec[1]
        wind_strength = ca.sqrt(wind_x**2 + wind_y**2 + 1e-8)
        wind_direction = ca_safe_atan2(wind_y, wind_x)
        
        # ---- Reconstruct Wave ----
        wave_len = wave_params[0]
        wave_dir = wave_params[1]
        wave_amp = wave_params[2]
        
        # ---- Compute intermediate quantities (CasADi-native) ----
        speed = ca.sqrt(vel_x**2 + vel_y**2 + 1e-8)
        
        # --- Wave influence (simplified for CasADi) ---
        # In full model, this uses wave spectral parameters. Here use simple sinusoidal model.
        wave_number = 2 * ca.pi / (wave_len + 1e-6)
        wave_phase = wave_number * (pos_x * ca.cos(wave_dir) + pos_y * ca.sin(wave_dir)) - (2 * ca.pi / 10.0) * t
        wave_elevation = wave_amp * ca.sin(wave_phase)
        wave_slope_x = wave_amp * wave_number * ca.cos(wave_phase) * ca.cos(wave_dir)
        wave_slope_y = wave_amp * wave_number * ca.cos(wave_phase) * ca.sin(wave_dir)
        
        # --- Apparent wind (CasADi-compatible computation) ---
        # wind_rel_x = wind_x - vel_x, wind_rel_y = wind_y - vel_y (in boat frame)
        wind_rel_x = wind_x - (vel_x * ca.cos(yaw) - vel_y * ca.sin(yaw))
        wind_rel_y = wind_y - (vel_x * ca.sin(yaw) + vel_y * ca.cos(yaw))
        ap_wind_speed = ca.sqrt(wind_rel_x**2 + wind_rel_y**2 + 1e-8)
        ap_wind_angle = ca_safe_atan2(wind_rel_y, wind_rel_x)
        
        # --- Damping (CasADi expressions) ---
        damping_x = DAMPING_INVARIANT_X * vel_x
        damping_y = DAMPING_INVARIANT_Y * vel_y
        damping_z = DAMPING_INVARIANT_Z * vel_z * ca.sqrt(ca.fabs(vel_z) + 1e-8)
        damping_yaw = DAMPING_INVARIANT_YAW * yaw_rate
        damping_pitch = DAMPING_INVARIANT_PITCH * pitch_rate
        damping_roll = DAMPING_INVARIANT_ROLL * roll_rate
        
        # --- Hydrostatic force (CasADi) ---
        # Simplified: only gravity and buoyancy (pos_z-dependent)
        hydrostatic_x = -HYDROSTATIC_EFF_X * wave_slope_x
        hydrostatic_y = -HYDROSTATIC_EFF_Y * wave_slope_y
        hydrostatic_z = HYDROSTATIC_INVARIANT_Z  # - WATER_DENSITY * WATERLINE_AREA * GRAVITY * pos_z (simplified)
        
        # --- Wave impedance (CasADi-safe: use ca.if_else instead of Python if) ---
        wave_imp = ca.if_else(speed > 1e-6, 
                               WAVE_IMPEDANCE_INVARIANT * speed * vel_x,
                               0.0)
        
        # --- Rudder force (CasADi) ---
        # F_rudder ~ speed^2 * sin(rudder_angle)
        rudder_f_y = -0.5 * WATER_DENSITY * RUDDER_BLADE_AREA * speed * speed * ca.sin(rudder_cmd)
        rudder_f_x = 0.0  # forward component (typically minimal)
        
        # --- Lateral force & separation (CasADi) ---
        # Simplified keel/lateral force (CasADi-compatible version of calculate_lateral_force)
        drift_angle = ca_safe_atan2(vel_y, vel_x)
        keel_f_y = ca.if_else(speed > 1e-6,
                               0.5 * WATER_DENSITY * LATERAL_AREA * speed * speed * ca.sin(drift_angle),
                               0.0)
        # Separation (0 = no stall, 1 = full stall)
        separation = ca.fmax(0.0, ca.fmin(1.0, (ca.fabs(drift_angle) - 0.2) / (ca.pi / 2 - 0.2)))
        keel_f_x = 0.0
        
        # --- Sail force (CasADi) ---
        # F_sail ~ speed^2 * sin(apparent_angle) or cos(apparent_angle)
        sail_f_x = ca.if_else(ap_wind_speed > 1e-6,
                               0.5 * AIR_DENSITY * SAIL_AREA * ap_wind_speed * ap_wind_speed * ca.cos(ap_wind_angle - sail_cmd),
                               0.0)
        sail_f_y = ca.if_else(ap_wind_speed > 1e-6,
                               0.5 * AIR_DENSITY * SAIL_AREA * ap_wind_speed * ap_wind_speed * ca.sin(ap_wind_angle - sail_cmd),
                               0.0)
        
        # ---- Kinematics (position and orientation rate) ----
        delta_pos_x = vel_x * ca.cos(yaw) - vel_y * ca.sin(yaw)
        delta_pos_y = vel_y * ca.cos(yaw) + vel_x * ca.sin(yaw)
        delta_pos_z = vel_z
        
        delta_roll = roll_rate
        delta_pitch = pitch_rate * ca.cos(roll) - yaw_rate * ca.sin(roll)
        delta_yaw = (yaw_rate * ca.cos(roll) + pitch_rate * ca.sin(roll)) / (ca.cos(pitch) + 1e-8)
        
        # ---- Dynamics (velocity and angular rate) ----
        delta_vel_x = (delta_yaw * vel_y 
                      + (sail_f_x + keel_f_x + rudder_f_x + damping_x + wave_imp + hydrostatic_x) / MASS)
        
        delta_vel_y = (-delta_yaw * vel_x 
                      + ((sail_f_y + keel_f_y + rudder_f_y) * ca.cos(roll) + hydrostatic_y + damping_y) / MASS)
        
        delta_vel_z = (((sail_f_y + keel_f_y + rudder_f_y) * ca.sin(roll) 
                       + hydrostatic_z - GRAVITY_FORCE + damping_z) / MASS)
        
        delta_roll_rate = (hydrostatic_z * wave_slope_y 
                          - sail_f_y * SAIL_PRESSURE_POINT_HEIGHT + damping_roll) / MOI_X
        
        delta_pitch_rate = (sail_f_x * SAIL_PRESSURE_POINT_HEIGHT 
                           - hydrostatic_z * wave_slope_x * ca.cos(roll)
                           + damping_pitch 
                           - (MOI_X - MOI_Z) * roll_rate * yaw_rate) / MOI_Y
        
        delta_yaw_rate = (damping_yaw 
                         - rudder_f_y * DISTANCE_COG_RUDDER
                         + sail_f_y * DISTANCE_COG_SAIL_PRESSURE_POINT
                         + sail_f_x * ca.sin(sail_cmd) * DISTANCE_MAST_SAIL_PRESSURE_POINT
                         + keel_f_y * (DISTANCE_COG_KEEL_PRESSURE_POINT * (1 - separation)
                                     + DISTANCE_COG_KEEL_MIDDLE * separation)) / MOI_Z
        
        # ---- Actuator dynamics (first-order) ----
        # Rudder: move towards rudder_cmd with rate limit
        max_rudder_rate = np.pi*0.1/ 30  # ~6 deg/s
        delta_rudder = ca.fmax(-max_rudder_rate, ca.fmin(max_rudder_rate, rudder_cmd - rudder_angle))
        
        # Sail: move towards sail_cmd with rate limit
        max_sail_rate = np.pi*0.1/ 10  # ~18 deg/s
        delta_sail = ca.fmax(-max_sail_rate, ca.fmin(max_sail_rate, sail_cmd - sail_angle))

        # ---- State update (Euler integration) ----
        x_next = ca.vertcat(
            pos_x + delta_pos_x * dt,
            pos_y + delta_pos_y * dt,
            pos_z + delta_pos_z * dt,
            roll + delta_roll * dt,
            pitch + delta_pitch * dt,
            yaw + delta_yaw * dt,
            vel_x + delta_vel_x * dt,
            vel_y + delta_vel_y * dt,
            vel_z + delta_vel_z * dt,
            roll_rate + delta_roll_rate * dt,
            pitch_rate + delta_pitch_rate * dt,
            yaw_rate + delta_yaw_rate * dt,
            rudder_angle + delta_rudder * dt,
            sail_angle + delta_sail * dt
        )
        
        f_dyn_fn = ca.Function('f_dyn', [x, u, wind_vec, wave_params, t], [x_next])
        return f_dyn_fn
    
    def _compute_lookahead_point(self, boat_pos: np.ndarray, global_traj: np.ndarray,
                                  start_idx: int, lookahead_steps: int) -> np.ndarray:
        """
        Pick the k-th waypoint ahead of the current waypoint.
        
        Args:
            boat_pos: current boat position [x, y] (unused, kept for interface compatibility)
            global_traj: global trajectory as Nx2 array
            start_idx: current waypoint index
            lookahead_steps: number of steps ahead to look
        
        Returns:
            [x, y] of the look-ahead waypoint
        """
        n_wp = len(global_traj)
        lookahead_idx = (start_idx + lookahead_steps) % n_wp
        return global_traj[lookahead_idx, :2]
    
    def solve(self, global_traj: np.ndarray,
              next_wp_idx: int,
              environment: List,
              cur_time: float,
              use_warm_start: bool = True,
              current_state: Optional[np.ndarray] = None) -> Tuple[float, float, bool]:
        """
        Solve MPC and return optimal rudder and sail angle commands.
        
        Args:
            pos_x, pos_y, pos_z: boat position (m)
            roll, pitch, yaw: boat attitude (rad)
            vel_x, vel_y, vel_z: boat velocity (m/s)
            roll_rate, pitch_rate, yaw_rate: angular velocities (rad/s)
            rudder_angle: current rudder angle (rad)
            sail_angle: current sail angle (rad)
            global_traj: global trajectory (Nx2 array of waypoints)
            next_wp_idx: index of next waypoint to track
            environment: [sail_angle_ref, rudder_angle_ref, wind, wave, obstacles]
            cur_time: current simulation time (s)
            use_warm_start: whether to warm-start from previous solution
        
        Returns:
            (rudder_cmd, sail_cmd, success): optimal commands and solve success flag
        """
        
        N = self.cfg.horizon

        # ---- Initial state ----
        # If caller provided current_state, use it (preferred). Otherwise try to
        # construct x0 from the environment or fall back to zeros.
        if current_state is not None and len(current_state) >= 14:
            x0 = np.asarray(current_state[:14], dtype=float)
        else:
            # Try to populate x0 from environment (some entries may be present)
            # environment is a list-like: indices for SAIL_ANGLE, RUDDER_ANGLE, TRUE_WIND, WAVE, OBSTACLES
            x0 = np.zeros((14,), dtype=float)
            try:
                # position and orientation unknown here; keep zeros as fallback
                x0[12] = float(environment[RUDDER_ANGLE]) if len(environment) > RUDDER_ANGLE and environment[RUDDER_ANGLE] is not None else 0.0
                x0[13] = float(environment[SAIL_ANGLE]) if len(environment) > SAIL_ANGLE and environment[SAIL_ANGLE] is not None else 0.0
            except Exception:
                pass
        
        # ---- Extract reference trajectory (next N waypoints) ----
        trajectory_ref = np.zeros((2, N))
        terminal_point = global_traj[(next_wp_idx + N - 1) % len(global_traj), :2]  # (x, y)
        
        for k in range(N):
            wp_idx = (next_wp_idx + k) % len(global_traj)
            trajectory_ref[:, k] = global_traj[wp_idx, :2]  # (x, y)
        
        # ---- Compute look-ahead point for heading reference ----
        # Pick the k-th waypoint ahead of the current waypoint (where k = lookahead_steps)
        lookahead_point = self._compute_lookahead_point(
            x0, global_traj, next_wp_idx, self.cfg.lookahead_steps
        )
        # Use the look-ahead point as the heading reference for the whole horizon
        # i.e., keep the reference constant for every prediction step
        for k in range(N):
            trajectory_ref[:, k] = lookahead_point
        # Compute scalar heading reference from current boat position to lookahead point
        try:
            dx_la = lookahead_point[0] - x0[0]
            dy_la = lookahead_point[1] - x0[1]
            ref_heading_val = float(np.arctan2(dy_la, dx_la))
        except Exception:
            ref_heading_val = 0.0
        
        # ---- Extract environment parameters ----
        wind = environment[2]  # TrueWind namedtuple
        wind_vec = np.array([wind.x, wind.y])
        
        # Wave parameters: support multiple wave object types (JONSWAP or simple Wave)
        wave = environment[3]  # Wave object or model
        try:
            # try common attributes
            wave_len = float(getattr(wave, 'length', getattr(wave, 'L', 1.0)))
            wave_dir = float(getattr(wave, 'direction', getattr(wave, 'dir', 0.0)))
            wave_amp = float(getattr(wave, 'amplitude', getattr(wave, 'A', 0.0)))
        except Exception:
            # fallback defaults
            wave_len = 1.0
            wave_dir = 0.0
            wave_amp = 0.0
        wave_params = np.array([wave_len, wave_dir, wave_amp])
        
        # Extract obstacles
        obs_list = environment[4] if len(environment) > 4 else []
        obstacles = np.zeros((3, 10))
        n_obstacles = min(len(obs_list), 10)
        for i, obs in enumerate(obs_list[:10]):
            if hasattr(obs, 'get_pos'):  # Obstacle_Object
                pos = obs.get_pos()
                obstacles[0, i] = pos[0]
                obstacles[1, i] = pos[1]
                obstacles[2, i] = getattr(obs, 'radius', 5.0)
            elif hasattr(obs, 'x'):  # SimpleObstacle or dict-like
                obstacles[0, i] = obs.x
                obstacles[1, i] = obs.y
                obstacles[2, i] = obs.radius
        
        # ---- Build parameter vector ----
        params = np.concatenate([
            x0,  # nx
            trajectory_ref.flatten(),  # 2*N
            np.array([ref_heading_val]),  # 1
            terminal_point,  # 2
            obstacles.flatten(),  # 3*10
            [n_obstacles],  # 1
            wind_vec,  # 2
            wave_params,  # 3
            [cur_time]  # 1
        ])
        
        # ---- Initial guess ----
        if use_warm_start and self.X_prev is not None:
            # Shift previous solution forward
            X_init = np.concatenate([self.X_prev[:, 1:], self.X_prev[:, -1:]], axis=1)
        else:
            # Simple initialization: linearly interpolate from x0
            X_init = np.tile(x0[:, np.newaxis], (1, N + 1))
        
        if use_warm_start and self.U_prev is not None:
            U_init = np.concatenate([self.U_prev[:, 1:], self.U_prev[:, -1:]], axis=1)
        else:
            U_init = np.zeros((self.nu, N))  # neutral controls
        
        x_init = np.concatenate([X_init.flatten(), U_init.flatten()])
        
        # ---- Solve ----
        try:
            # Build correct bounds for nonlinear constraints using stored ng
            ng = getattr(self, 'ng', None)
            if ng is None or ng == 0:
                # As a safe fallback, try to infer number of constraints from solver if available
                try:
                    ng = int(self.solver.size_in('g'))
                except Exception:
                    ng = 0

            if ng > 0:
                ubg = np.zeros((ng,))
                lbg = -np.inf * np.ones((ng,))
            else:
                # If we still don't know ng, pass empty arrays (solver will error if needed)
                ubg = np.array([])
                lbg = np.array([])

            # --- Debugging: evaluate constraint vector and Jacobian at initial guess to detect NaNs ---
            try:
                if hasattr(self, 'g_func') and self.g_func is not None:
                    g_val = np.array(self.g_func(x_init, params)).flatten()
                    if np.any(np.isnan(g_val)):
                        idxs = np.where(np.isnan(g_val))[0]
                        print(f"[MPC DEBUG] NaN in constraint vector at indices: {idxs[:10]}")
                    # Check Jacobian
                    if hasattr(self, 'Jg_func') and self.Jg_func is not None:
                        Jg_val = np.array(self.Jg_func(x_init, params))
                        # Jg_val shape may be (ng, nx*(N+1)+nu*N)
                        nan_rows, nan_cols = np.where(np.isnan(Jg_val))
                        if nan_rows.size > 0:
                            print(f"[MPC DEBUG] NaN in Jacobian g at (row,col) sample: {(nan_rows[:5], nan_cols[:5])}")
            except Exception as dbg_e:
                print(f"[MPC DEBUG] evaluating g/jacobian failed: {dbg_e}")

            # ---- Build variable bounds (lbx, ubx) ----
            # Decision variables are [X (flattened), U (flattened)]
            # X shape: (nx, N+1), U shape: (nu, N)
            n_vars = x_init.size
            lbx = -np.inf * np.ones((n_vars,))
            ubx = np.inf * np.ones((n_vars,))
            
            # ---- Set bounds on U (control inputs) ----
            # U is stored after X in the flattened vector
            # X occupies indices [0, nx*(N+1)), U occupies [nx*(N+1), n_vars)
            x_size = self.nx * (N + 1)
            u_start = x_size
            
            # For each control step k in [0, N):
            for k in range(N):
                # Rudder angle (U[0, k]): constrained to [-rudder_limit, rudder_limit]
                rudder_idx = u_start + k * self.nu + 0
                lbx[rudder_idx] = -self.cfg.rudder_limit
                ubx[rudder_idx] = self.cfg.rudder_limit
                
                # Sail angle (U[1, k]): constrained to [-sail_limit, sail_limit]
                sail_idx = u_start + k * self.nu + 1
                lbx[sail_idx] = -self.cfg.sail_limit
                ubx[sail_idx] = self.cfg.sail_limit
            
            # ---- Optional: Set reasonable state bounds ----
            # You can add bounds on state variables if desired (e.g., velocity limits, angle wrapping)
            # For now, we leave X states unbounded (handled implicitly by dynamics)

            sol = self.solver(x0=x_init, p=params, lbx=lbx, ubx=ubx, ubg=ubg, lbg=lbg)
            
            # Extract solution
            x_opt = np.array(sol['x']).flatten()
            X_opt = x_opt[:self.nx * (N + 1)].reshape(self.nx, N + 1)
            U_opt = x_opt[self.nx * (N + 1):].reshape(self.nu, N)
            
            # Cache for warm-start
            self.X_prev = X_opt
            self.U_prev = U_opt
            
            # Return first control (rudder, sail)
            return float(U_opt[0, 0]), float(U_opt[1, 0]), True
        
        except Exception as e:
            # Fallback: use zero control
            print(f"MPC solver failed: {e}")
            return 0.0, 0.0, False


# ============================================================================
# CasADi helper: angle difference (CasADi-compatible)
# ============================================================================

def angle_diff_ca(ref: ca.MX, actual: ca.MX) -> ca.MX:
    """
    Compute shortest angle difference (CasADi).
    
    Args:
        ref: reference angle (MX)
        actual: actual angle (MX)
    
    Returns:
        angle difference in [-pi, pi]
    """
    diff = ref - actual
    return ca.atan2(ca.sin(diff), ca.cos(diff))


# ============================================================================
# Example usage / test
# ============================================================================

if __name__ == "__main__":
    print("MPC Path Tracker module loaded successfully.")
    
    # Create tracker with default config
    tracker = MPCPathTracker()
    print(f"MPC horizon: {tracker.cfg.horizon} steps, dt: {tracker.cfg.dt} s")
