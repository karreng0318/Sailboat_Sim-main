import casadi as ca
import numpy as np
from collections import namedtuple
from simulation import *
from sail_angle import sail_angle


# Helper function for angle wrapping
def angle_difference(a, b):
    """Compute shortest angle difference (a - b) wrapped to [-pi, pi]."""
    return ca.atan2(ca.sin(a - b), ca.cos(a - b))


# Assume all necessary imports and constants (DT, N, MASS, W_*, etc.) 
# from your preceding script are available in the execution environment.
##################################################################################################
N = 50  # prediction horizon
DT = 0.1  # timestep
# Weights for cost function
W_pos_trackable = 10.0  # weight for position tracking
W_heading_trackable = 5.0  # weight for heading tracking
W_deviation_global = 10.0  # weight for global deviation from global trajectory path
W_rudder_change = 1.0  # weight for rudder change rate
W_Stall = 100.0  # weight for stall prevention
W_obstacle = 100.0  # weight for obstacle avoidance
W_upwind = 50.0  # weight for upwind sailing
W_downwind = 10.0  # weight for downwind sailing
W_sail_change = 1.0  # weight for sail change rate
MIN_VEL = 0.5  # minimum velocity to consider for stall
# State Indices
POS_X, POS_Y, POS_Z = 0, 1, 2
ROLL, PITCH, YAW = 3, 4, 5
VEL_X, VEL_Y, VEL_Z = 6, 7, 8
ROLL_RATE, PITCH_RATE, YAW_RATE = 9, 10, 11
RUDDER_ANGLE, SAIL_ANGLE = 12, 13

# Note: Environment constants (SAIL_ANGLE, RUDDER_ANGLE, TRUE_WIND, WAVE, OBSTACLES)
# are imported from simulation.py via "from simulation import *"

class HeadingController:

    def __init__(self):
        self.summed_error = 0.0
        self.factor = 1.0  # Default factor, may be set elsewhere
        self.KP = 0.06553181 
        self.KD = 0.21632544
        self.KI = -0.005
        self.sample_time = 0.5

    def control(self, desired_heading, heading, yaw_rate, speed, roll, drift_angle=0):
        self.KP =  0.06553181 
        self.KD = 0.21632544
        self.KI = -0.005
        self.sample_time = 0.5
        # calculate error, difference and sum of error
        heading_error = desired_heading - heading  
        
        # Wrap angle to [-pi, pi] using CasADi-safe method (atan2-based)
        # This works for both float and CasADi symbolic variables
        heading_error = ca.atan2(ca.sin(heading_error), ca.cos(heading_error))
            
        self.summed_error += self.sample_time * (heading_error - drift_angle)
        
        # avoid high gains at low speed (singularity)
        # Use ca.if_else for CasADi compatibility
        speed_safe = ca.if_else(speed < 0.3, 0.3, speed)
        factor2 = -1. / self.factor / speed_safe**2 / ca.cos(roll) 
        
        # control equation
        rudder_angle = factor2 * (self.KP * heading_error + self.KI * self.summed_error - self.KD * yaw_rate)
        
        # rudder restriction and anti-windup
        # Use ca.if_else for CasADi compatibility
        from numpy import pi as numpy_pi
        rudder_limited = ca.if_else(
            ca.fabs(rudder_angle) > 75./180*numpy_pi,
            ca.sign(rudder_angle) * 75./180*numpy_pi,
            rudder_angle
        )
        
        # Update summed error only if not saturated (simplified)
        self.summed_error = (rudder_limited/factor2 - (self.KP * heading_error - self.KD * yaw_rate)) / self.KI
        
        return rudder_limited
controller = HeadingController()
def mpc_solver(pos_x, pos_y, yaw, vel_x, vel_y, roll, pitch, vel_z, roll_rate, pitch_rate, yaw_rate,
                    look_ahead_point, environment: dict, prev_heading_reference, cur_time):
    """Set up the MPC solver using CasADi."""

    # 1. Initialize Opti stack
    opti = ca.Opti()

    # 2. Define optimization variables (X is 14xN+1, U is 1xN)
    X = opti.variable(14, N + 1)
    U = opti.variable(1, N) # U is the desired heading reference

    # 3. Define parameters
    X0 = opti.parameter(14)
    H_ref = opti.parameter(1) # For tracking initial heading reference
    P_L = opti.parameter(3)   # For look_ahead_point (x, y, z=0)

    # Safely extract initial rudder/sail values for X0 (from environment list)
    # environment is a list: [sail_angle, rudder_angle, true_wind, wave, obstacles]
    rudder_env = environment[RUDDER_ANGLE] if len(environment) > RUDDER_ANGLE else 0.0
    sail_env = environment[SAIL_ANGLE] if len(environment) > SAIL_ANGLE else 0.0

    initial_state = ca.vertcat(
        pos_x, pos_y, 0.0,
        roll, pitch, yaw,
        vel_x, vel_y, vel_z,
        roll_rate, pitch_rate, yaw_rate,
        rudder_env, sail_env
    )
    opti.set_value(X0, initial_state)
    opti.set_value(H_ref, prev_heading_reference)
    opti.set_value(P_L, ca.vertcat(look_ahead_point[0], look_ahead_point[1], 0.0))

    # Aliases for symbolic creation of dynamics function
    x, u = ca.SX.sym('x', 14), ca.SX.sym('u', 1) 
    
    # --- SIMPLIFIED DYNAMICS (to avoid free variables from environment/cur_time) ---
    # For MPC, we use a simple kinematic model that depends only on state x and control u
    # This avoids trying to pass time-varying environment data through the optimizer
    
    pos_x_sym, pos_y_sym, pos_z_sym = x[POS_X], x[POS_Y], x[POS_Z]
    roll_sym, pitch_sym, yaw_sym = x[ROLL], x[PITCH], x[YAW]
    vel_x_sym, vel_y_sym, vel_z_sym = x[VEL_X], x[VEL_Y], x[VEL_Z]
    roll_rate_sym, pitch_rate_sym, yaw_rate_sym = x[ROLL_RATE], x[PITCH_RATE], x[YAW_RATE]
    rudder_angle, sail_angle_current = x[RUDDER_ANGLE], x[SAIL_ANGLE]
    
    # Speed and desired rudder angle
    speed = ca.sqrt(vel_x_sym**2 + vel_y_sym**2)
    speed_safe = ca.if_else(speed < 0.1, 0.1, speed)
    desired_rudder = u[0]  # Control input is desired rudder angle
    
    # ===== SIMPLIFIED KINEMATIC + CONTROL DYNAMICS =====
    # Position updates (basic kinematics)
    delta_pos_x = vel_x_sym * ca.cos(yaw_sym) - vel_y_sym * ca.sin(yaw_sym)
    delta_pos_y = vel_x_sym * ca.sin(yaw_sym) + vel_y_sym * ca.cos(yaw_sym)
    delta_pos_z = 0.1 * (0.0 - pos_z_sym)  # Return to surface (z=0)
    
    # Orientation updates
    delta_roll = roll_rate_sym
    delta_pitch = pitch_rate_sym * ca.cos(roll_sym) - yaw_rate_sym * ca.sin(roll_sym)
    delta_yaw = yaw_rate_sym * ca.cos(roll_sym) + pitch_rate_sym * ca.sin(roll_sym)
    
    # Velocity: simple model with control response
    # Forward velocity increases slightly
    delta_vel_x = 0.5 * ca.sin(desired_rudder) - 0.1 * vel_x_sym
    # Lateral velocity: response to rudder and yaw rate
    delta_vel_y = desired_rudder * speed_safe - 0.2 * yaw_rate_sym * vel_x_sym - 0.1 * vel_y_sym
    # Vertical velocity: return to equilibrium
    delta_vel_z = -0.2 * vel_z_sym
    
    # Angular rates: control response with damping
    # Rudder creates yaw rate
    delta_yaw_rate = desired_rudder * speed_safe * 2.0 - 0.5 * yaw_rate_sym
    # Roll and pitch damping
    delta_roll_rate = -0.5 * roll_rate_sym
    delta_pitch_rate = -0.5 * pitch_rate_sym
    
    # Rudder dynamics (first-order response to control input)
    delta_rudder = 2.0 * (desired_rudder - rudder_angle)
    # Sail angle (fixed or slow response)
    delta_sail = 0.0
    
    # Build x_next vector
    x_next = ca.vertcat(
        x[POS_X] + delta_pos_x * DT,
        x[POS_Y] + delta_pos_y * DT,
        x[POS_Z] + delta_pos_z * DT,
        x[ROLL] + delta_roll * DT,
        x[PITCH] + delta_pitch * DT,
        x[YAW] + delta_yaw * DT,
        x[VEL_X] + delta_vel_x * DT,
        x[VEL_Y] + delta_vel_y * DT,
        x[VEL_Z] + delta_vel_z * DT,
        x[ROLL_RATE] + delta_roll_rate * DT,
        x[PITCH_RATE] + delta_pitch_rate * DT,
        x[YAW_RATE] + delta_yaw_rate * DT,
        rudder_angle + delta_rudder * DT,
        sail_angle_current + delta_sail * DT
    )

    # Create the dynamics function - all dependencies are on [x, u]
    f_dyn = ca.Function('f_dyn', [x, u], [x_next], ['x', 'u'], ['x_next'])
    
    # 4. Set Initial State Constraint
    opti.subject_to(X[:, 0] == X0)

    # 5. Define Objective (Cost) and Constraints (Dynamics and Box Constraints)
    cost = 0
    for k in range(N):
        xk = X[:, k]
        uk = U[:, k]
        xk_next = X[:, k+1]

        # A. Dynamics Constraint (Continuity)
        opti.subject_to(xk_next == f_dyn(xk, uk))

        # B. Cost Calculation 
        
        # Look-ahead point tracking
        cost += W_deviation_global * ca.sumsqr(xk_next[POS_X:POS_Y+1] - P_L[0:2])
        
        # Heading tracking (U is the desired heading reference)
        cost += W_heading_trackable * ca.sumsqr(angle_difference(xk[YAW], uk[0]))

        # Control input change penalties (Smoothness)
        if k > 0:
            cost += W_rudder_change * ca.sumsqr(X[RUDDER_ANGLE, k] - X[RUDDER_ANGLE, k-1])
            cost += W_sail_change * ca.sumsqr(X[SAIL_ANGLE, k] - X[SAIL_ANGLE, k-1])
            cost += 1.0 * ca.sumsqr(U[:, k] - U[:, k-1]) # Reference heading rate penalty

        # Stall prevention
        current_speed = ca.sqrt(xk_next[VEL_X]**2 + xk_next[VEL_Y]**2)
        cost += W_Stall * ca.sumsqr(ca.fmax(0, MIN_VEL - current_speed))

        # C. Obstacle avoidance
        # environment is a list: [sail_angle, rudder_angle, true_wind, wave, obstacles]
        obstacles = environment[OBSTACLES] if len(environment) > OBSTACLES else []
        if obstacles:
            for obs in obstacles:
                # Obstacle_Object has .pos and .radius attributes
                obs_x, obs_y = obs.pos if hasattr(obs, 'pos') else (obs['x'], obs['y'])
                obs_radius = obs.radius if hasattr(obs, 'radius') else obs['radius']
                dist_to_obs = ca.sqrt((xk_next[POS_X] - obs_x)**2 + (xk_next[POS_Y] - obs_y)**2)
                cost += W_obstacle * ca.sumsqr(ca.fmax(0, obs_radius + 5.0 - dist_to_obs))

    # Initial control constraint (U[0] must equal H_ref, which is prev_heading_reference)
    opti.subject_to(U[0, 0] == H_ref[0]) 

    # 6. Apply Box/Hard Constraints
    MAX_RUDDER = ca.pi / 4 
    opti.subject_to(-MAX_RUDDER <= X[RUDDER_ANGLE, :])
    opti.subject_to(X[RUDDER_ANGLE, :] <= MAX_RUDDER)
    
    MAX_SAIL = ca.pi / 2 
    opti.subject_to(0.0 <= X[SAIL_ANGLE, :]) 
    opti.subject_to(X[SAIL_ANGLE, :] <= MAX_SAIL)

    MAX_TILT = 40.0 * ca.pi / 180.0
    pitch_limit = 15.0 * ca.pi / 180.0
    opti.subject_to(-MAX_TILT <= X[ROLL, :])
    opti.subject_to(X[ROLL, :] <= MAX_TILT)
    opti.subject_to(-pitch_limit <= X[PITCH, :])
    opti.subject_to(X[PITCH, :] <= pitch_limit)

    # 7. Set Objective
    opti.minimize(cost)

    # 8. Configure Solver
    p_opts = {"print_time": 0, "verbose": False}
    s_opts = {
        "max_iter": 500, 
        "print_level": 0,
        "mu_strategy": "monotone",
        "acceptable_tol": 1e-4,
        "acceptable_obj_change_tol": 1e-4,
        "acceptable_constr_viol_tol": 1e-3,
        "tol": 1e-4,
        "constr_viol_tol": 1e-3,
        "nlp_scaling_method": "gradient-based"
    }
    opti.solver('ipopt', p_opts, s_opts)

    return opti