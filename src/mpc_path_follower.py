import numpy as np
import casadi as ca
from dataclasses import dataclass
from typing import List, Tuple, Optional
from math import sqrt, sin, cos, atan2
from sail_angle import sail_angle
from scipy.integrate import ode
import yaml
from simulation import *
from heading_controller import heading_controller
from sail_angle import sail_angle

config_path = os.path.join(os.path.dirname(__file__), 'sim_params_config.yaml')
try:
    with open(config_path, 'r') as sim_params:
        param_dict = yaml.load(sim_params, Loader=yaml.SafeLoader)
except FileNotFoundError:
    raise FileNotFoundError(f"Could not find sim_params_config.yaml at {config_path}")
# Boat
BOAT_LENGTH                       = param_dict['boat']['length']
MASS                              = param_dict['boat']['mass']
HULL_SPEED                        = param_dict['boat']['hull_speed']
LATERAL_AREA                      = param_dict['boat']['lateral_area']
WATERLINE_AREA                    = param_dict['boat']['waterline_area']
HEIGHT_BOUYANCY                   = param_dict['boat']['height_bouyancy']
# MOI : moment of inertia
GEOMETRICAL_MOI_X                 = param_dict['boat']['geometrical_moi_x']
GEOMETRICAL_MOI_Y                 = param_dict['boat']['geometrical_moi_y']
MOI_X                             = param_dict['boat']['moi_x']
MOI_Y                             = param_dict['boat']['moi_y']
MOI_Z                             = param_dict['boat']['moi_z']
# COG : center of gravity
DISTANCE_COG_RUDDER               = param_dict['boat']['distance_cog_rudder']
DISTANCE_COG_SAIL_PRESSURE_POINT  = param_dict['boat']['distance_cog_sail_pressure_point']
DISTANCE_COG_KEEL_PRESSURE_POINT  = param_dict['boat']['distance_cog_keel_pressure_point']
DISTANCE_MAST_SAIL_PRESSURE_POINT = param_dict['boat']['distance_mast_sail_pressure_point']
# Sail
SAIL_LENGTH                       = param_dict['boat']['sail']['length']
SAIL_HEIGHT                       = param_dict['boat']['sail']['height']
SAIL_AREA                         = param_dict['boat']['sail']['area']
SAIL_STRETCHING                   = param_dict['boat']['sail']['stretching']
SAIL_PRESSURE_POINT_HEIGHT        = param_dict['boat']['sail']['pressure_point_height']
# Keel
KEEL_LENGTH                       = param_dict['boat']['keel']['length']
KEEL_HEIGHT                       = param_dict['boat']['keel']['height']
KEEL_STRETCHING                   = param_dict['boat']['keel']['stretching']
# Rudder
RUDDER_BLADE_AREA                 = param_dict['boat']['rudder']['area']
RUDDER_STRETCHING                 = param_dict['boat']['rudder']['stretching']
# Damping
ALONG_DAMPING                     = param_dict['boat']['along_damping']
TRANSVERSE_DAMPING                = param_dict['boat']['transverse_damping']
DAMPING_Z                         = param_dict['boat']['damping_z']
YAW_TIMECONSTANT                  = param_dict['boat']['yaw_timeconstant']
PITCH_DAMPING                     = param_dict['boat']['pitch_damping']
ROLL_DAMPING                      = param_dict['boat']['roll_damping']
# Physical constants
WATER_DENSITY                     = param_dict['environment']['water_density']
WATER_VISCOSITY                   = param_dict['environment']['water_viscosity']
AIR_VISCOSITY                     = param_dict['environment']['air_viscosity']
AIR_DENSITY                       = param_dict['environment']['air_density']
GRAVITY                           = param_dict['environment']['gravity']


###################################################################################################
# Invariants
# Rudder force
#RUDDER_FORCE_INVARIANT_X = -(WATER_DENSITY / 2) * RUDDER_BLADE_AREA
#RUDDER_FORCE_INVARIANT_Y = 2 * pi * (WATER_DENSITY / 2) * RUDDER_BLADE_AREA
# Wave impedance
WAVE_IMPEDANCE_INVARIANT = (WATER_DENSITY / 2) * LATERAL_AREA
# Hydrostatic force
HYDROSTATIC_EFF_X        = HEIGHT_BOUYANCY + (WATER_DENSITY / MASS) * GEOMETRICAL_MOI_X
HYDROSTATIC_EFF_Y        = HEIGHT_BOUYANCY + (WATER_DENSITY / MASS) * GEOMETRICAL_MOI_Y
HYDROSTATIC_INVARIANT_Z  =  - WATER_DENSITY * WATERLINE_AREA * GRAVITY
GRAVITY_FORCE            = MASS * GRAVITY
# Damping
DAMPING_INVARIANT_X      = -MASS / ALONG_DAMPING
DAMPING_INVARIANT_Y      = -MASS / TRANSVERSE_DAMPING
DAMPING_INVARIANT_Z      = -.5 * DAMPING_Z * sqrt(WATER_DENSITY * WATERLINE_AREA * GRAVITY * MASS)
DAMPING_INVARIANT_YAW    = -(MOI_Z / YAW_TIMECONSTANT)
DAMPING_INVARIANT_PITCH  = -2 * PITCH_DAMPING * sqrt(MOI_Y * MASS * GRAVITY * HYDROSTATIC_EFF_Y)
DAMPING_INVARIANT_ROLL   = -2 * ROLL_DAMPING * sqrt(MOI_X * MASS * GRAVITY * HYDROSTATIC_EFF_X)


###################################################################################################
# Structured data
# Environment
TrueWind         = namedtuple('TrueWind', 'x, y, strength, direction')
ApparentWind     = namedtuple('ApparentWind', 'x, y, angle, speed')
Wave             = namedtuple('Wave', 'length, direction, amplitude')
WaveVector       = namedtuple('WaveVector', 'x, y')
WaveInfluence    = namedtuple('WaveInfluence', 'height, gradient_x, gradient_y')
# Simple obstacle representation (kept for backward-compatibility / simple static obstacles)
SimpleObstacle   = namedtuple('SimpleObstacle', 'x, y, radius, type')
# Forces
RudderForce      = namedtuple('RudderForce', 'x, y')
LateralForce     = namedtuple('LateralForce', 'x, y')
SailForce        = namedtuple('SailForce', 'x, y')
HydrostaticForce = namedtuple('HydrostaticForce', 'x, y, z')
Damping          = namedtuple('Damping', 'x, y, z, yaw, pitch, roll')


###################################################################################################




###################################################################################################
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


# Control limits
RUDDER_LIMIT = 30.0 * pi / 180.0  # max rudder angle in radians
SAIL_ANGLE_LIMIT = 80.0 * pi / 180.0  # max sail angle in radians
MIN_VEL = 0.5  # minimum boat speed for control in m/s

def saturate(value, min_value, max_value):
    """Saturate a value between min_value and max_value."""
    return max(min(value, max_value), min_value)
def wrap_to_pi(angle):
    """Wrap angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi
def angle_difference(angle1, angle2):
    """Compute the smallest difference between two angles."""
    diff = angle1 - angle2
    return wrap_to_pi(diff)
def normalize_angle(angle):
    """Normalize angle to [0, 2*pi]."""
    return angle % (2 * np.pi)
def compute_distance(point1, point2):
    """Compute Euclidean distance between two points."""
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def mpc_path_tracking(pos_x, pos_y, yaw, vel_x, vel_y, roll, pitch, vel_z, roll_rate, pitch_rate, yaw_rate,
                    next_wp_idx,global_traj, environment: dict, prev_heading_reference, cur_time):
    # --- symbolic vars ---
    nx = 14
    nu = 1

    X = ca.MX.sym('X', nx, N + 1)   # states over horizon
    U = ca.MX.sym('U', nu, N)       # control (heading ref) over horizon
    X0 = ca.MX.sym('X0', nx)        # initial state parameter
    H_ref = ca.MX.sym('H_ref', 1)   # extra parameter (if needed)

    # We'll build a single-step dynamics function f_dyn(x, u) -> x_next
    # Create state and control symbols for the one-step function
    x = ca.MX.sym('x', nx)
    u = ca.MX.sym('u', nu)

    # Map components from x for readability (indices per your original)
    pos_x_s, pos_y_s, pos_z_s = x[0], x[1], x[2]
    roll_s, pitch_s, yaw_s = x[3], x[4], x[5]
    vel_x_s, vel_y_s, vel_z_s = x[6], x[7], x[8]
    roll_rate_s, pitch_rate_s, yaw_rate_s = x[9], x[10], x[11]
    rudder_angle_s, sail_angle_s = x[12], x[13]

    # --- compute intermediate quantities ---
    speed = ca.sqrt(vel_x_s**2 + vel_y_s**2 + 1e-8)  # avoid zero division
    wave = environment.get(WAVE)
    true_wind = environment.get(TRUE_WIND)

    # ---- IMPORTANT: the following helper functions must be CASADI-compatible ----
    # calculate_wave_influence, calculate_apparent_wind, sail_angle,
    # calculate_damping, calculate_hydrostatic_force, calculate_wave_impedance,
    # calculate_rudder_force, calculate_lateral_force, calculate_sail_force
    #
    # If your helper functions are not CasADi expressions, wrap them to accept plain numbers
    # or rebuild them with CasADi primitives.

    # Example placeholders (replace with your real functions)
    # Each should accept CASADI MX variables and return MX-compatible outputs.
    # e.g. calculate_apparent_wind returns an object/tuple with .angle and .speed fields (MX)
    def calculate_wave_influence_c(x_pos, y_pos, yaw_in, wave_obj, t):
        return ca.MX.zeros(3)  # placeholder

    def calculate_apparent_wind_c(yaw_in, vx, vy, true_wind_obj, roll_in):
        # return a simple struct-like MX (use a tuple)
        ang = ca.MX(0.0)
        spd = ca.MX(0.0)
        return ca.vertcat(ang, spd)  # [angle, speed]

    def sail_angle_c(ap_wind_angle, ap_wind_speed, stretch):
        return ca.MX(0.0)

    def calculate_damping_c(vx, vy, vz, rr, pr, yr):
        return ca.MX.zeros(3)  # x,y,z or struct as needed

    def calculate_hydrostatic_force_c(zero, roll_in, pitch_in, wave_inf):
        # returns (force_vec, x_hs, y_hs)
        return ca.MX.zeros(3), ca.MX(0.0), ca.MX(0.0)

    def calculate_wave_impedance_c(vx, spd):
        return ca.MX(0.0)

    def calculate_rudder_force_c(spd, rudder_ang):
        return ca.MX.zeros(3)

    def calculate_lateral_force_c(vx, vy, roll_in, spd):
        return ca.MX.zeros(3), ca.MX(0.0)

    def calculate_sail_force_c(roll_in, ap_wind, sail_ang):
        return ca.MX.zeros(3)

    # Use casadi helpers above to compute dynamics algebraically
    wave_influence = calculate_wave_influence_c(pos_x_s, pos_y_s, yaw_s, wave, cur_time)
    ap_wind_vec = calculate_apparent_wind_c(yaw_s, vel_x_s, vel_y_s, true_wind, roll_s)
    ap_wind_angle = ap_wind_vec[0]
    ap_wind_speed = ap_wind_vec[1]

    sail_angle_calc = sail_angle_c(ap_wind_angle, ap_wind_speed, SAIL_STRETCHING)

    damping = calculate_damping_c(vel_x_s, vel_y_s, vel_z_s, roll_rate_s, pitch_rate_s, yaw_rate_s)
    hydrostatic_force, x_hs, y_hs = calculate_hydrostatic_force_c(0.0, roll_s, pitch_s, wave_influence)
    wave_impedance = calculate_wave_impedance_c(vel_x_s, speed)
    rudder_force = calculate_rudder_force_c(speed, rudder_angle_s)
    lateral_force, lateral_separation = calculate_lateral_force_c(vel_x_s, vel_y_s, roll_s, speed)
    sail_force = calculate_sail_force_c(roll_s, ap_wind_vec, sail_angle_calc)

    # Kinematics (as in your original)
    delta_pos_x = vel_x_s * ca.cos(yaw_s) - vel_y_s * ca.sin(yaw_s)
    delta_pos_y = vel_y_s * ca.cos(yaw_s) + vel_x_s * ca.sin(yaw_s)
    delta_pos_z = vel_z_s
    delta_roll  = roll_rate_s
    delta_pitch = pitch_rate_s * ca.cos(roll_s) - yaw_rate_s * ca.sin(roll_s)
    delta_yaw   = yaw_rate_s * ca.cos(roll_s) + pitch_rate_s * ca.sin(roll_s)

    delta_vel_x = delta_yaw * vel_y_s + (sail_force[0] + lateral_force[0] + rudder_force[0] + damping[0] + wave_impedance + hydrostatic_force[0]) / MASS
    delta_vel_y = -delta_yaw * vel_x_s + (((sail_force[1] + lateral_force[1] + rudder_force[1]) * ca.cos(roll_s) + hydrostatic_force[1] + damping[1]) / MASS)
    delta_vel_z = (((sail_force[1] + lateral_force[1] + rudder_force[1]) * ca.sin(roll_s) + hydrostatic_force[2] - GRAVITY_FORCE + damping[2]) / MASS)

    delta_roll_rate  = (hydrostatic_force[2] * y_hs - sail_force[1] * SAIL_PRESSURE_POINT_HEIGHT + damping[0]) / MOI_X
    delta_pitch_rate = (sail_force[0] * SAIL_PRESSURE_POINT_HEIGHT - hydrostatic_force[2] * x_hs * ca.cos(roll_s) + damping[1] - (MOI_X - MOI_Z) * roll_rate_s * yaw_rate_s) / MOI_Y
    delta_yaw_rate   = (damping[2] - rudder_force[1] * DISTANCE_COG_RUDDER + sail_force[1] * DISTANCE_COG_SAIL_PRESSURE_POINT + sail_force[0] * ca.sin(sail_angle_calc) * DISTANCE_MAST_SAIL_PRESSURE_POINT + lateral_force[1] * (DISTANCE_COG_KEEL_PRESSURE_POINT * (1 - lateral_separation) + DISTANCE_COG_KEEL_MIDDLE * lateral_separation)) / MOI_Z

    # Rudder is computed by an internal heading controller given the control input u (heading reference)
    # NOTE: heading_controller.control must be CASADI-compatible or treated as an algebraic mapping.
    # If it's not, approximate with a simple PD inside the graph:
    desired_heading = u[0]
    # Simple PD rudder policy (replace with heading_controller if CASADI-compatible)
    Kp = 1.0
    Kd = 0.1
    yaw_err = angle_difference(desired_heading, yaw_s)
    rudder_angle_cmd = ca.fmax(-ca.pi/4, ca.fmin(ca.pi/4, Kp * yaw_err - Kd * yaw_rate_s))

    # Build x_next
    x_next = ca.vertcat(
        pos_x_s + delta_pos_x * DT,
        pos_y_s + delta_pos_y * DT,
        pos_z_s + delta_pos_z * DT,
        roll_s + delta_roll * DT,
        pitch_s + delta_pitch * DT,
        yaw_s + delta_yaw * DT,
        vel_x_s + delta_vel_x * DT,
        vel_y_s + delta_vel_y * DT,
        vel_z_s + delta_vel_z * DT,
        roll_rate_s + delta_roll_rate * DT,
        pitch_rate_s + delta_pitch_rate * DT,
        yaw_rate_s + delta_yaw_rate * DT,
        rudder_angle_cmd,        # new rudder angle
        sail_angle_calc          # sail angle (algebraic)
    )

    f_dyn = ca.Function('f_dyn', [x, u], [x_next], ['x', 'u'], ['x_next'])

    # --- Build NLP (costs & constraints) ---
    cost = 0
    g = []

    for k in range(N):
        xk = X[:, k]
        uk = U[:, k]
        xk_next = X[:, k+1]

        # dynamics constraint
        g.append(xk_next - f_dyn(xk, uk))

        # previous angles for change penalties
        prev_sail_angle = X[13, k-1] if k > 0 else current_sail_angle
        prev_rudder_angle = X[12, k-1] if k > 0 else current_rudder_angle

        # tracking cost to look ahead point (assume look_ahead_point is a length-3 vector or tuple)
        cost += W_deviation_global * ca.sumsqr(xk_next[0:2] - ca.vertcat(look_ahead_point[0], look_ahead_point[1]))
        # heading tracking cost (we use U as heading reference)
        cost += W_heading_trackable * ca.sumsqr(angle_difference(xk[5], uk[0]))
        # actuator change penalties
        if k > 0:
            cost += W_rudder_change * (xk[12] - prev_rudder_angle)**2
        cost += W_sail_change * (xk[13] - prev_sail_angle)**2
        # stall prevention (penalize speeds below MIN_VEL)
        speed_k = ca.sqrt(xk[6]**2 + xk[7]**2 + 1e-8)
        cost += W_Stall * (ca.fmax(0, MIN_VEL - speed_k))**2
        # wind-related terms: ap_wind must be re-evaluated per-step if needed (here we used precomputed ap_wind)
        # upwind/downwind costs (simple proxy)
        # NOTE: We don't have ap_wind_angle per-step in this simplified template.

        # obstacle avoidance if provided
        if 'obstacles' in environment:
            for obs in environment['obstacles']:
                # Expect obs to be a simple object / dict with x,y,radius (scalars)
                obs_x, obs_y, obs_radius = obs.x, obs.y, obs.radius
                dist_to_obs = ca.sqrt((xk_next[0] - obs_x)**2 + (xk_next[1] - obs_y)**2)
                cost += W_obstacle * ca.sumsqr(ca.fmax(0, obs_radius + 5.0 - dist_to_obs))

    # Soft equality to previous heading reference for first control action (example)
    g.append(U[0, 0] - prev_heading_reference)

    # Collate constraints
    g = ca.vertcat(*g)

    # Decision variables (stack X and U into vector)
    opt_vars = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))

    # NLP and solver
    nlp = {'x': opt_vars, 'f': cost, 'g': g, 'p': ca.vertcat(X0, H_ref)}
    solver = ca.nlpsol('solver', 'ipopt', nlp, {'ipopt.print_level': 0, 'print_time': 0})

    # --- Provide indexing info for calling solver ---
    nX = nx * (N + 1)
    nU = nu * N
    info = {
        'nx': nx,
        'nu': nu,
        'N': N,
        'nX': nX,
        'nU': nU,
        'opt_vars_shape': opt_vars.shape,
        'X_sym': X,
        'U_sym': U,
        'X0_sym': X0,
        'H_ref_sym': H_ref,
        'f_dyn': f_dyn,
        'solver': solver
    }

    return solver, info
    
    