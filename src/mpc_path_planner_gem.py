import casadi as ca
import numpy as np

# --- Placeholder Constants and Helper Functions (MUST BE DEFINED FOR RUNNING) ---

# Horizon and Time Step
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
MIN_VEL = 0.5  # minimum velocity to consider for stall
WAVE = 'wave'
TRUE_WIND = 'true_wind'

# Placeholder objects (assuming they are structured objects or dicts)
class PseudoVector:
    def __init__(self, x, y, z=0, roll=0.0, pitch=0.0, yaw=0.0):
        self.x = x
        self.y = y
        self.z = z
        self.roll = roll
        self.pitch = pitch
        self.yaw = yaw
        # angle and speed for horizontal components
        try:
            self.angle = ca.atan2(y, x)
            self.speed = ca.sqrt(x**2 + y**2)
        except Exception:
            # fallback for non-casadi inputs
            self.angle = 0.0
            self.speed = 0.0

class PseudoEnvironment:
    def __init__(self, angle, speed):
        self.angle = angle
        self.speed = speed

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

heading_controller = HeadingController()

# Placeholder for complex dynamics calculations
def calculate_wave_influence(pos_x, pos_y, yaw, wave, cur_time):
    # Returns an influence factor or vector
    return PseudoVector(0.01 * ca.sin(cur_time), 0.0, 0.0)

def calculate_apparent_wind(yaw, vel_x, vel_y, true_wind, roll):
    # Returns apparent wind speed and angle relative to boat
    # Placeholder: boat speed subtracts from true wind speed
    vel_boat_global_x = vel_x * ca.cos(yaw) - vel_y * ca.sin(yaw)
    vel_boat_global_y = vel_y * ca.cos(yaw) + vel_x * ca.sin(yaw)
    # Support both PseudoEnvironment (speed/angle) and simulator TrueWind (strength/direction)
    tw_speed = getattr(true_wind, 'speed', None)
    if tw_speed is None:
        tw_speed = getattr(true_wind, 'strength', 0.0)
    tw_angle = getattr(true_wind, 'angle', None)
    if tw_angle is None:
        tw_angle = getattr(true_wind, 'direction', 0.0)

    true_wind_global_x = tw_speed * ca.cos(tw_angle)
    true_wind_global_y = tw_speed * ca.sin(tw_angle)
    
    apparent_x_global = true_wind_global_x - vel_boat_global_x
    apparent_y_global = true_wind_global_y - vel_boat_global_y
    
    # Convert apparent wind back to boat frame (vel_x is forward)
    apparent_x_boat = apparent_x_global * ca.cos(yaw) + apparent_y_global * ca.sin(yaw)
    apparent_y_boat = apparent_y_global * ca.cos(yaw) - apparent_x_global * ca.sin(yaw)
    
    # Calculate relative angle (apparent wind angle relative to boat's x-axis)
    apparent_angle = ca.atan2(apparent_y_boat, apparent_x_boat)
    
    return PseudoEnvironment(apparent_angle, ca.sqrt(apparent_x_boat**2 + apparent_y_boat**2))

def sail_angle(apparent_wind_angle, apparent_wind_speed, sail_stretching):
    # Simple placeholder: angle set proportional to wind angle and stretching limit
    return ca.fmax(ca.fmin(ca.fabs(apparent_wind_angle) * sail_stretching, ca.pi/2), 0.0)

def calculate_damping(vel_x, vel_y, vel_z, roll_rate, pitch_rate, yaw_rate):
    # Simple linear damping placeholder
    k = 1.0
    return PseudoVector(-k*vel_x, -k*vel_y, -k*vel_z, -k*roll_rate, -k*pitch_rate, -k*yaw_rate)

def calculate_hydrostatic_force(pos_z, roll, pitch, wave_influence):
    # Buoyancy placeholder (depends on roll, pitch, and displacement)
    z_hs = 0.0
    x_hs = 0.0
    y_hs = 0.0
    # Restoring force: proportional to roll/pitch displacement
    force_z = 1000 * (0 - pos_z) + 500 * (ca.cos(roll) + ca.cos(pitch))
    force_x = 500 * ca.sin(pitch)
    force_y = 500 * ca.sin(roll)
    return PseudoVector(force_x, force_y, force_z), x_hs, y_hs

def calculate_wave_impedance(vel_x, speed):
    # Placeholder for wave drag
    return -0.5 * speed**2 * 0.1

def calculate_rudder_force(speed, rudder_angle):
    # Rudder force proportional to speed squared and angle (mostly lateral)
    force = 0.5 * speed**2 * 10 * rudder_angle
    return PseudoVector(-0.1 * force * ca.cos(rudder_angle), force * ca.cos(rudder_angle), 0)

def calculate_lateral_force(vel_x, vel_y, roll, speed):
    # Keel/Lateral drag proportional to lateral velocity (vel_y)
    force_y = -100 * vel_y * speed
    return PseudoVector(0, force_y, 0), 0 # lateral_separation placeholder

def calculate_sail_force(roll, apparent_wind, sail_angle_calc):
    # Lift and drag forces based on apparent wind speed and angle
    CL = 2 * ca.pi * ca.sin(apparent_wind.angle - sail_angle_calc)
    CD = 0.5
    
    Lift = 0.5 * apparent_wind.speed**2 * CL
    Drag = 0.5 * apparent_wind.speed**2 * CD
    
    # Rotate forces to boat frame (x is forward, y is lateral)
    # The actual wind angle is apparent_wind.angle.
    # The sail is set at sail_angle_calc relative to the mast/boom.
    # Simplified calculation:
    force_y = Lift * ca.cos(sail_angle_calc) - Drag * ca.sin(sail_angle_calc)
    force_x = -Lift * ca.sin(sail_angle_calc) - Drag * ca.cos(sail_angle_calc)
    
    # Force applied mostly horizontally, slightly depending on roll for stability
    return PseudoVector(force_x, force_y, -0.01 * ca.sin(roll))

def angle_difference(a, b):
    # Computes smallest angle difference (a - b)
    return ca.fmod(a - b + ca.pi, 2 * ca.pi) - ca.pi

# --- THE COMPLETED MPC FUNCTION ---

from simulation import SAIL_ANGLE as SIM_SAIL_ANGLE, RUDDER_ANGLE as SIM_RUDDER_ANGLE, TRUE_WIND as SIM_TRUE_WIND, WAVE as SIM_WAVE


def mpc_solver(pos_x, pos_y, yaw, vel_x, vel_y, roll, pitch, vel_z, roll_rate, pitch_rate, yaw_rate,
                    look_ahead_point, environment: dict, prev_heading_reference, cur_time):
    """Set up the MPC solver using CasADi."""

    # 1. Initialize Opti stack
    opti = ca.Opti()

    # 2. Define optimization variables (X is 14xN+1, U is 1xN)
    X = opti.variable(14, N + 1)
    U = opti.variable(1, N) # U is the desired heading reference

    # 3. Define parameters (initial state and reference/look-ahead point)
    X0 = opti.parameter(14)
    H_ref = opti.parameter(1) # For tracking initial heading reference
    P_L = opti.parameter(3)   # For look_ahead_point (x, y, z=0)

    # Set parameter values
    # Safely extract sail and rudder values from the provided environment structure.
    # The simulator uses an `environment` list where indices are defined in simulation.py.
    try:
        rudder_env = environment[SIM_RUDDER_ANGLE]
        sail_env = environment[SIM_SAIL_ANGLE]
    except Exception:
        # Fallback: if environment is a dict or missing keys, try common dict keys or default to 0.
        if isinstance(environment, dict):
            rudder_env = environment.get('rudder_angle', 0.0)
            sail_env = environment.get('sail_angle', 0.0)
        else:
            rudder_env = 0.0
            sail_env = 0.0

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

    # Aliases for readability
    x, u = ca.SX.sym('x', 14), ca.SX.sym('u', 1) # symbolic for dynamics function
    
    # Dynamic calculations (copied from original code, now using symbolic 'x' and 'u')
    pos_x_sym, pos_y_sym, pos_z_sym = x[POS_X], x[POS_Y], x[POS_Z]
    roll_sym, pitch_sym, yaw_sym = x[ROLL], x[PITCH], x[YAW]
    vel_x_sym, vel_y_sym, vel_z_sym = x[VEL_X], x[VEL_Y], x[VEL_Z]
    roll_rate_sym, pitch_rate_sym, yaw_rate_sym = x[ROLL_RATE], x[PITCH_RATE], x[YAW_RATE]
    
    # Calculate actual rudder angle based on control input (u, desired heading)
    rudder_angle_sym = heading_controller.control(u[0], yaw_sym, yaw_rate_sym, ca.sqrt(vel_x_sym**2 + vel_y_sym**2), roll_sym, drift_angle=0)

    # For force calulations needed values
    speed = ca.sqrt(vel_x_sym**2 + vel_y_sym**2)
    wave_influence = calculate_wave_influence(pos_x_sym, pos_y_sym, yaw_sym, environment[SIM_WAVE], cur_time)
    apparent_wind = calculate_apparent_wind(yaw_sym, vel_x_sym, vel_y_sym, environment[SIM_TRUE_WIND], roll_sym)

    sail_angle_calc = sail_angle(apparent_wind.angle, apparent_wind.speed, SAIL_STRETCHING)
    
    # Force calculation
    damping = calculate_damping(vel_x_sym, vel_y_sym, vel_z_sym, roll_rate_sym, pitch_rate_sym, yaw_rate_sym)
    hydrostatic_force, x_hs, y_hs = calculate_hydrostatic_force(pos_z_sym, roll_sym, pitch_sym, wave_influence)
    
    wave_impedance = calculate_wave_impedance(vel_x_sym, speed)
    rudder_force = calculate_rudder_force(speed, rudder_angle_sym)
    lateral_force, lateral_separation = calculate_lateral_force(vel_x_sym, vel_y_sym, roll_sym, speed)
    sail_force = calculate_sail_force(roll_sym, apparent_wind, sail_angle_calc)

    # Calculate changes (DERIVATIVES)
    delta_pos_x = vel_x_sym * ca.cos(yaw_sym) - vel_y_sym * ca.sin(yaw_sym)
    delta_pos_y = vel_y_sym * ca.cos(yaw_sym) + vel_x_sym * ca.sin(yaw_sym)
    delta_pos_z = vel_z_sym
    delta_roll  = roll_rate_sym
    delta_pitch = pitch_rate_sym * ca.cos(roll_sym) - yaw_rate_sym * ca.sin(roll_sym)
    delta_yaw   = yaw_rate_sym * ca.cos(roll_sym) + pitch_rate_sym * ca.sin(roll_sym)
    
    delta_vel_x = delta_yaw * vel_y_sym + (sail_force.x + lateral_force.x + rudder_force.x + damping.x + wave_impedance + hydrostatic_force.x) / MASS
     
    delta_vel_y = -delta_yaw * vel_x_sym + \
                  ((sail_force.y + lateral_force.y + rudder_force.y) * ca.cos(roll_sym) + \
                  hydrostatic_force.y + \
                   damping.y) / MASS

    delta_vel_z = ((sail_force.y + lateral_force.y + rudder_force.y) * ca.sin(roll_sym) + \
                  hydrostatic_force.z - GRAVITY_FORCE + damping.z) / MASS
                   
    delta_roll_rate  = (hydrostatic_force.z * y_hs
                        - sail_force.y * SAIL_PRESSURE_POINT_HEIGHT
                        + damping.roll) / MOI_X

    delta_pitch_rate = (sail_force.x * SAIL_PRESSURE_POINT_HEIGHT
                        - hydrostatic_force.z * x_hs * ca.cos(roll_sym)
                        + damping.pitch
                        - (MOI_X - MOI_Z) * roll_rate_sym * yaw_rate_sym) / MOI_Y
    
    delta_yaw_rate   = (damping.yaw
                        - rudder_force.y * DISTANCE_COG_RUDDER
                        + sail_force.y * DISTANCE_COG_SAIL_PRESSURE_POINT
                        + sail_force.x * ca.sin(sail_angle_calc) * DISTANCE_MAST_SAIL_PRESSURE_POINT
                        + lateral_force.y * (DISTANCE_COG_KEEL_PRESSURE_POINT * (1-lateral_separation)\
                                            + DISTANCE_COG_KEEL_MIDDLE * lateral_separation))/ MOI_Z
    
    # Integrate (Euler Integration)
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
        rudder_angle_sym,                   # Current rudder angle (from controller)
        sail_angle_calc                     # Current sail angle (from environment)
    )

    f_dyn = ca.Function('f_dyn', [x, u], [x_next], ['x', 'u'], ['x_next'])
    # SIMPLIFIED DYNAMICS (to avoid free variable issues with environment-dependent forces)
    # Use basic kinematics + simple speed/heading dynamics
    # This avoids capturing undefined environment variables
    speed = ca.sqrt(vel_x_sym**2 + vel_y_sym**2)
    speed_safe = ca.if_else(speed < 0.1, 0.1, speed)

    # Simplified dynamics: just use kinematics + basic control response
    # Position updates (kinematic)
    x_pos_new = x[POS_X] + vel_x_sym * ca.cos(x[YAW]) * DT - vel_y_sym * ca.sin(x[YAW]) * DT
    y_pos_new = x[POS_Y] + vel_x_sym * ca.sin(x[YAW]) * DT + vel_y_sym * ca.cos(x[YAW]) * DT
    z_pos_new = x[POS_Z]  # Depth changes negligible in short horizon

    # Orientation updates (integrate rates)
    roll_new = x[ROLL] + roll_rate_sym * DT
    pitch_new = x[PITCH] + (pitch_rate_sym * ca.cos(roll_sym) - yaw_rate_sym * ca.sin(roll_sym)) * DT
    yaw_new = x[YAW] + (yaw_rate_sym * ca.cos(roll_sym) + pitch_rate_sym * ca.sin(roll_sym)) * DT

    # Velocity: assume some damping and control response
    # Rudder turns the boat (yaw rate proportional to rudder angle and speed)
    yaw_rate_new = rudder_angle_sym * speed_safe * 2.0 - yaw_rate_sym * 0.5  # Simple yaw control

    # Forward speed slightly increases (sail provides thrust), with damping
    vel_x_new = vel_x_sym + (0.5 * ca.sin(u[0]) - 0.1 * vel_x_sym) * DT
    vel_y_new = vel_y_sym - 0.2 * yaw_rate_new * vel_x_new * DT - 0.1 * vel_y_sym  # Centrifugal + damping
    vel_z_new = vel_z_sym - 0.1 * vel_z_sym  # Damping in depth

    # Rate damping
    roll_rate_new = roll_rate_sym - 0.5 * roll_rate_sym * DT
    pitch_rate_new = pitch_rate_sym - 0.5 * pitch_rate_sym * DT

    # Rudder and sail angles (from control and environment, fixed in this step)
    rudder_angle_new = rudder_angle_sym
    sail_angle_new = 0.3  # Assume fixed for simplicity

    # Build simplified x_next
    x_next_simple = ca.vertcat(
        x_pos_new, y_pos_new, z_pos_new,
        roll_new, pitch_new, yaw_new,
        vel_x_new, vel_y_new, vel_z_new,
        roll_rate_new, pitch_rate_new, yaw_rate_new,
        rudder_angle_new, sail_angle_new
    )

    f_dyn = ca.Function('f_dyn', [x, u], [x_next_simple], ['x', 'u'], ['x_next'])
    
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

        # B. Cost Calculation (using xk_next for cost, xk for change calculation)
        
        # Look-ahead point tracking
        cost += W_deviation_global * ca.sumsqr(xk_next[POS_X:POS_Y+1] - P_L[0:2])
        
        # Heading tracking (U is the desired heading reference)
        cost += W_heading_trackable * ca.sumsqr(angle_difference(xk[YAW], uk[0]))

        # Control input change penalties (Smoothness)
        # Note: Your original code had issues accessing X[12,k-1] as 'X' is MX type. 
        # Using the previous step's state is simpler with Opti.
        if k > 0:
            cost += W_rudder_change * (X[RUDDER_ANGLE, k] - X[RUDDER_ANGLE, k-1])**2
            cost += W_sail_change * (X[SAIL_ANGLE, k] - X[SAIL_ANGLE, k-1])**2
            
            # Control rate for the *reference* heading U (smooth control command)
            cost += 1.0 * ca.sumsqr(U[:, k] - U[:, k-1]) # Small penalty on reference heading change

        # Stall prevention (speed magnitude)
        current_speed = ca.sqrt(xk_next[VEL_X]**2 + xk_next[VEL_Y]**2)
        cost += W_Stall * ca.sumsqr(ca.fmax(0, MIN_VEL - current_speed))
        
        # Sailing efficiency (avoiding no-go zone / dead downwind)
        # The apparent_wind needs to be re-calculated using the symbolic variable xk
        ap_wind_k = calculate_apparent_wind(xk[YAW], xk[VEL_X], xk[VEL_Y], environment[SIM_TRUE_WIND], xk[ROLL])
        cost += W_upwind * ca.sumsqr(ca.fmax(0, ca.cos(ap_wind_k.angle)))       # Penalize sailing directly into the wind (angle close to 0)
        cost += W_downwind * ca.sumsqr(ca.fmax(0, -ca.cos(ap_wind_k.angle)))   # Penalize sailing dead downwind (angle close to pi)


        # C. Obstacle avoidance
        if 'obstacles' in environment:
            for obs in environment['obstacles']:
                obs_x, obs_y, obs_radius = obs['x'], obs['y'], obs['radius']
                dist_to_obs = ca.sqrt((xk_next[POS_X] - obs_x)**2 + (xk_next[POS_Y] - obs_y)**2)
                cost += W_obstacle * ca.sumsqr(ca.fmax(0, obs_radius + 5.0 - dist_to_obs))  # 5.0m safety distance

    # Constraint to maintain the initial control command close to the previous reference
    opti.subject_to(U[0, 0] == H_ref[0]) 

    # 6. Apply Box/Hard Constraints
    # Rudder angle bounds (physical limits)
    MAX_RUDDER = ca.pi / 4 # e.g., 45 degrees
    opti.subject_to(-MAX_RUDDER <= X[RUDDER_ANGLE, :])
    opti.subject_to(X[RUDDER_ANGLE, :] <= MAX_RUDDER)
    
    # Sail angle bounds (physical limits)
    MAX_SAIL = ca.pi / 2 # e.g., 90 degrees
    opti.subject_to(0.0 <= X[SAIL_ANGLE, :]) # Sail cannot go negative
    opti.subject_to(X[SAIL_ANGLE, :] <= MAX_SAIL)

    # Roll/Pitch bounds (stability)
    MAX_TILT = 40 * ca.pi / 180  # 40 degrees in radians
    opti.subject_to(-MAX_TILT <= X[ROLL, :])
    opti.subject_to(X[ROLL, :] <= MAX_TILT)
    pitch_limit = 15 * ca.pi / 180
    opti.subject_to(-pitch_limit <= X[PITCH, :])
    opti.subject_to(X[PITCH, :] <= pitch_limit)

    # 7. Set Objective
    opti.minimize(cost)

    # 8. Configure Solver
    p_opts = {"print_time": 0, "verbose": False}
    s_opts = {"max_iter": 500, "print_level": 0} 
    opti.solver('ipopt', p_opts, s_opts)

    # Return the Opti stack ready for solution
    return opti
