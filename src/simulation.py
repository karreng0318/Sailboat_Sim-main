#!/usr/bin/env python3
# -*- coding: utf-8 -*-
''' This module simulates a sailboat with 6 degrees of freedom. '''


###################################################################################################
# Standard import
from sys         import argv
from math        import pi, sin as math_sin, cos as math_cos, atan, atan2 as math_atan2, sqrt as math_sqrt, copysign, degrees, radians, modf
from collections import namedtuple
from time import perf_counter

# Import CasADi for symbolic computation support
import casadi as ca

# Create CasADi-aware wrappers for trig functions
def sin(x):
    """Sin that works with both numeric and CasADi symbolic types."""
    try:
        if isinstance(x, (ca.SX, ca.MX, ca.DM)):
            return ca.sin(x)
    except Exception:
        pass
    return math_sin(x)

def cos(x):
    """Cos that works with both numeric and CasADi symbolic types."""
    try:
        if isinstance(x, (ca.SX, ca.MX, ca.DM)):
            return ca.cos(x)
    except Exception:
        pass
    return math_cos(x)

def atan2(y, x):
    """Atan2 that works with both numeric and CasADi symbolic types."""
    try:
        if isinstance(y, (ca.SX, ca.MX, ca.DM)) or isinstance(x, (ca.SX, ca.MX, ca.DM)):
            return ca.atan2(y, x)
    except Exception:
        pass
    return math_atan2(y, x)

def sqrt(x):
    """Sqrt that works with both numeric and CasADi symbolic types."""
    try:
        if isinstance(x, (ca.SX, ca.MX, ca.DM)):
            return ca.sqrt(x)
    except Exception:
        pass
    return math_sqrt(x)


###################################################################################################
# Library import
import numpy as np
import yaml
from scipy.integrate import ode

###################################################################################################
# Load simulation parameters
import os
import yaml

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

# Roll-free plant used by the evaluation. The yaml value moi_x = 25.6 is the
# Darmstadt simulator as published; it gives a 0.60 s roll period, shorter than
# the shortest wave in the buoy spectrum. SAILBOAT_PLANT=shipped restores it
# and the linear buoyancy, which can pull the hull downward once it clears the
# water. The default keeps buoyancy at zero in that state and uses a wet roll
# inertia from the hull breadth implied by the waterplane.
#   k_wp = sqrt(geometrical_moi_x / waterline_area) = 0.40 m
#   beam B = k_wp * sqrt(12) = 1.39 m   (rectangular waterplane)
#   wet roll radius 0.70 B = 0.97 m     (Marchaj: yacht rig dominates roll inertia)
#   I_xx = mass * 0.97**2 = 330 kg m^2  -> roll period about 2.1 s
PLANT = os.environ.get("SAILBOAT_PLANT", "fixed").strip().lower()
if PLANT not in ("fixed", "shipped"):
    raise ValueError("SAILBOAT_PLANT must be 'fixed' or 'shipped'")
MOI_X_SHIPPED = float(MOI_X)
if PLANT == "fixed":
    MOI_X = float(os.environ.get("SAILBOAT_MOI_X", "330"))
    DAMPING_INVARIANT_ROLL = -2 * ROLL_DAMPING * sqrt(MOI_X * MASS * GRAVITY * HYDROSTATIC_EFF_X)
BUOYANCY_NONNEG = PLANT == "fixed"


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
# State description
POS_X,     POS_Y,      POS_Z,             \
ROLL,      PITCH,      YAW,               \
VEL_X,     VEL_Y,      VEL_Z,             \
ROLL_RATE, PITCH_RATE, YAW_RATE = range(12)

def initial_state():
    ''' Returns the initial state for a simulation.
        Consists of position, velocity, rotation and angular velocity. '''
    return np.array([0,
                     0,
                     0,
                     param_dict['simulator']['initial']['roll'],
                     param_dict['simulator']['initial']['pitch'],
                     param_dict['simulator']['initial']['yaw'],
                     param_dict['simulator']['initial']['vel_x'],
                     param_dict['simulator']['initial']['vel_y'],
                     param_dict['simulator']['initial']['vel_z'],
                     param_dict['simulator']['initial']['roll_rate'],
                     param_dict['simulator']['initial']['pitch_rate'],
                     param_dict['simulator']['initial']['yaw_rate']])


###################################################################################################
# Environment index description
# Keep a slot for obstacles so other modules can store moving/static obstacles
SAIL_ANGLE, RUDDER_ANGLE, TRUE_WIND, WAVE, OBSTACLES, WATER_CURRENT = range(6)


###################################################################################################
# Force calculations
# pylint: enable = C0326
def sign(value):
    ''' Implements the sign function. 
    
    param value: The value to get the sign from

    return: The sign of value {-1, 0, 1}
    '''
    # Be permissive: support numeric (float, np) and CasADi symbolic types.
    try:
        # If CasADi is available and value is a CasADi type, use casadi.sign
        import casadi as ca
        if isinstance(value, (ca.SX, ca.MX, ca.DM)):
            # casadi.sign returns -1, 0, or 1 for symbolic expressions
            return ca.sign(value)
    except Exception:
        # If casadi not available or other error, fall back to numeric handling
        pass

    # Numeric fallback: avoid boolean checks that fail for symbolic values
    try:
        # Convert to float if possible
        valf = float(value)
        return copysign(1, valf) if valf != 0.0 else 0
    except Exception:
        # As a safe fallback for unexpected types, try simple comparison
        try:
            return copysign(1, value) if value != 0 else 0
        except Exception:
            # Last resort: return 0
            return 0


def safe_divide(numerator, denominator, default=0):
    ''' Safely divide two values, handling both numeric and CasADi symbolic types.
    
    param numerator: The numerator
    param denominator: The denominator  
    param default: Value to return if denominator is zero (for numeric) or safe division (for symbolic)
    
    return: numerator / denominator, or handled safely if denominator ~ 0
    '''
    try:
        import casadi as ca
        if isinstance(numerator, (ca.SX, ca.MX, ca.DM)) or isinstance(denominator, (ca.SX, ca.MX, ca.DM)):
            # For symbolic, use ca.if_else to avoid division by zero
            return ca.if_else(ca.fabs(denominator) < 1e-10, default, numerator / denominator)
    except Exception:
        pass
    
    # Numeric: check if denominator is small and return default if so
    try:
        if abs(denominator) < 1e-10:
            return default
        return numerator / denominator
    except Exception:
        return default


def calculate_apparent_wind(yaw, vel_x, vel_y, true_wind,roll):
    ''' Calculate the apparent wind on the boat. 

    param yaw:          The heading of the boat [radians]
    param vel_x:        The velocity along the x-axis [m/s]
    param vel_y:        The velocity along the y-axis [m/s]
    param true_wind:    The true wind directions

    return: The apparent wind on the boat
    '''
    transformed_x = true_wind.x * cos(yaw) + true_wind.y * sin(yaw)*cos(roll)
    transformed_y = true_wind.x * -sin(yaw) + true_wind.y * cos(yaw)*cos(roll)

    apparent_x = transformed_x - vel_x
    apparent_y = transformed_y - vel_y
    apparent_angle = atan2(-apparent_y, -apparent_x)
    apparent_speed = sqrt(apparent_x**2 + apparent_y**2)

    return ApparentWind(x=apparent_x,
                        y=apparent_y,
                        angle=apparent_angle,
                        speed=apparent_speed)


def calculate_sail_force(roll, wind, sail_angle):
    ''' Calculate the force that is applied to the sail. 
    
    param roll:         The roll angle of the boat [radians]
    param wind:         The apparent wind on the boat  
    param sail_angle:   The angle of the main sail [radians]

    return: The force applied on the sail by the wind
    '''
    try:
        import casadi as ca
        is_symbolic = isinstance(wind.angle, (ca.SX, ca.MX, ca.DM)) or isinstance(sail_angle, (ca.SX, ca.MX, ca.DM))
    except Exception:
        is_symbolic = False
    
    # aoa : angle of attack
    aoa = wind.angle - sail_angle
    if is_symbolic:
        # Use ca.if_else for symbolic: if aoa * sail_angle < 0, set aoa to 0
        aoa = ca.if_else(aoa * sail_angle < 0, 0, aoa)
        # eff_aoa : effective angle of attack
        eff_aoa = ca.if_else(aoa < -pi / 2, pi + aoa, ca.if_else(aoa > pi / 2, -pi + aoa, aoa))
    else:
        # Numeric: use normal Python if
        if aoa * sail_angle < 0:
            aoa = 0
        # eff_aoa : effective angle of attack
        eff_aoa = aoa
        if aoa < -pi / 2:
            eff_aoa = pi + aoa
        elif aoa > pi / 2:
            eff_aoa = -pi + aoa

    pressure = (AIR_DENSITY / 2) * wind.speed**2 * cos(roll * cos(sail_angle))**2

    # Safe division: use ca.if_else for symbolic wind.speed to avoid division by zero
    if is_symbolic:
        friction = ca.if_else(ca.fabs(wind.speed) < 1e-10, 0, 
                              3.55 * ca.sqrt(AIR_VISCOSITY / (wind.speed * SAIL_LENGTH)))
    else:
        friction = 3.55 * sqrt(AIR_VISCOSITY / (wind.speed * SAIL_LENGTH)) \
                   if wind.speed != 0                                      \
                   else 0
    
    if is_symbolic:
        # CasADi-safe: use ca.exp and ca.fabs
        separation = 1 - ca.exp(-((ca.fabs(eff_aoa))/(pi/180*25))**2)
    else:
        separation = 1-np.exp(-((abs(eff_aoa))/(pi/180*25))**2)
    
    propulsion = (2 * pi * eff_aoa * sin(wind.angle)                                       \
                  -(friction + (4 * pi * eff_aoa**2 * separation) / SAIL_STRETCHING) * cos(wind.angle)) \
                  * SAIL_AREA * pressure

    transverse_force = (-2 * pi * eff_aoa * cos(wind.angle)                                      \
                        -(friction + (4 * pi * eff_aoa**2 * separation) / SAIL_STRETCHING) * sin(wind.angle)) \
                        * SAIL_AREA * pressure

    separated_propulsion = sign(aoa) * pressure * SAIL_AREA * sin(aoa)**2 * sin(sail_angle)
    separated_transverse_force = -sign(aoa) * pressure * SAIL_AREA * sin(aoa)**2 * cos(sail_angle)
    
    return SailForce(
        x=(1 - separation) * propulsion + separation * separated_propulsion,
        y=(1 - separation) * transverse_force + separation * separated_transverse_force)


def calculate_lateral_force(vel_x, vel_y, roll, speed):
    ''' Calculate the lateral force. 
    
    param vel_x:        The velocity along the x-axis   [m/s]
    param vel_y:        The velocity along the y-axis   [m/s]
    param roll:         The roll angle of the boat      [radians]
    param speed:        The total speed of the boat     [m/s]

    return: The force applied to the lateral plane of the boat
    '''
    try:
        import casadi as ca
        is_symbolic = isinstance(speed, (ca.SX, ca.MX, ca.DM))
    except Exception:
        is_symbolic = False
    
    pressure = (WATER_DENSITY / 2) * speed**2 * cos(roll)**2

    # Safe division: handle both symbolic and numeric speed
    if is_symbolic:
        friction = ca.if_else(ca.fabs(speed) < 1e-10, 0,
                              2.66 * ca.sqrt(WATER_VISCOSITY / (speed * KEEL_LENGTH)))
    else:
        friction = 2.66 * sqrt(WATER_VISCOSITY / (speed * KEEL_LENGTH)) \
                   if speed != 0                                        \
                   else 0

    #     aoa :           angle of attack
    # eff_aoa : effective angle of attack
    eff_aoa = aoa = atan2(vel_y, vel_x)
    
    if is_symbolic:
        # Use ca.if_else for symbolic aoa
        eff_aoa = ca.if_else(aoa < -pi / 2, pi + aoa, ca.if_else(aoa > pi / 2, -pi + aoa, aoa))
        # CasADi-safe: use ca.exp and ca.fabs
        separation = 1 - ca.exp(-((ca.fabs(eff_aoa))/(pi/180*25))**2)
    else:
        # Numeric: use normal Python if
        if aoa < -pi / 2:
            eff_aoa = pi + aoa
        elif aoa > pi / 2:
            eff_aoa = -pi + aoa
        separation = 1-np.exp(-((abs(eff_aoa))/(pi/180*25))**2)

    # Identical calculation for x and y
    tmp = -(friction + (4 * pi * eff_aoa**2 * separation) / KEEL_STRETCHING)
    
    separated_transverse_force = -sign(aoa) * pressure * SAIL_AREA * sin(aoa)**2
    
    return LateralForce(
        x=(1 - separation) * (tmp * cos(aoa) + 2 * pi * eff_aoa * sin(aoa)) * pressure * LATERAL_AREA,
        y=(1 - separation) * (tmp * sin(aoa) - 2 * pi * eff_aoa * cos(aoa)) * pressure * LATERAL_AREA + separation * separated_transverse_force)\
            , separation


def calculate_rudder_force(speed, rudder_angle):
    ''' Calculate the force that is applied to the rudder. 
   
    param speed:        The total speed of the boat [m/s]
    param rudder_angle: The angle of the rudder     [radians]

    return: The force applied to the rudder of the boat
    '''
    pressure = (WATER_DENSITY / 2) * speed**2
    return RudderForce(
        x=-(((4 * pi) / RUDDER_STRETCHING) * rudder_angle**2) * pressure * RUDDER_BLADE_AREA,
        y=2 * pi * pressure * RUDDER_BLADE_AREA * rudder_angle)


def calculate_wave_impedance(vel_x, speed):
    ''' Calculate the wave impedance. 
    
    param vel_x: The velocity along the x-axis  [m/s]    
    param speed: The total speed of the boat    [m/s]

    return: The force applied to the rudder of the boat
    '''
    #print(f"vel_x: {vel_x}, speed: {speed}")
    return -sign(vel_x) * speed**2 * (speed / HULL_SPEED)**2 * WAVE_IMPEDANCE_INVARIANT


def calculate_wave_influence(pos_x, pos_y, yaw, wave, time):
    ''' Calculate how the waves influence the boat. 
    
    param pos_x:    The boats position on the x-axis        [m]  
    param pos_y:    The boats position on the y-axis        [m]
    param yaw:      The heading of the boat                 [radians]        
    param wave:     The direction and length of the waves
    param time:     The simulation time                     [s]

    return: The influence of the waves on the boat
    '''
    # Support two wave types:
    # 1) Simple Wave namedtuple with fields length, direction, amplitude
    # 2) PiersonMoskowitz-like object implementing surface(x,y,t) -> (eta, grad_x, grad_y)
    try:
        # If wave has a surface method, use it for a realistic field
        surface = getattr(wave, 'surface', None)
        if callable(surface):
            eta, gx, gy = surface(pos_x, pos_y, time)
            # rotate gradients into body frame (yaw)
            grad_x = gx * cos(yaw) + gy * sin(yaw)
            grad_y = gy * cos(yaw) - gx * sin(yaw)
            return WaveInfluence(height=eta, gradient_x=grad_x, gradient_y=grad_y)
    except Exception:
        # fall back to simple model below
        pass

    # Fallback: monochromatic wave (existing behaviour)
    frequency = sqrt((2 * pi * GRAVITY) / wave.length)

    k = WaveVector(x=2 * pi / wave.length * cos(wave.direction),
                   y=2 * pi / wave.length * sin(wave.direction))

    factor = -wave.amplitude * cos(frequency * time - k.x * pos_x - k.y * pos_y)
    gradient_x = k.x * factor
    gradient_y = k.y * factor

    return WaveInfluence(
        height=wave.amplitude * sin(frequency * time - k.x * pos_x - k.y * pos_y),
        gradient_x=gradient_x * cos(yaw) + gradient_y * sin(yaw),
        gradient_y=gradient_y * cos(yaw) - gradient_x * sin(yaw))

    k = WaveVector(x=2 * pi / wave.length * cos(wave.direction),
                   y=2 * pi / wave.length * sin(wave.direction))

    factor = -wave.amplitude * cos(frequency * time - k.x * pos_x - k.y * pos_y)
    gradient_x = k.x * factor
    gradient_y = k.y * factor

    return WaveInfluence(
        height=wave.amplitude * sin(frequency * time - k.x * pos_x - k.y * pos_y),
        gradient_x=gradient_x * cos(yaw) + gradient_y * sin(yaw),
        gradient_y=gradient_y * cos(yaw) - gradient_x * sin(yaw))


def calculate_hydrostatic_force(pos_z, roll, pitch, wave_influence):
    ''' Calculate the hydrostatic force. 
    
    param pos_z:            The boats position on the z-axis        [m]  
    param roll:             The roll angle of the boat              [radians]
    param pitch:            The pitch angle of the boat             [radians]
    param wave_influence:   The influence of the waves on the boat     

    return: The force applied on the boat by the waves
    '''
    force = HYDROSTATIC_INVARIANT_Z * (pos_z - wave_influence.height) + GRAVITY_FORCE
    if BUOYANCY_NONNEG and force < 0.0:
        # Hull clear of the water: buoyancy vanishes, it cannot pull down.
        force = 0.0
    
    return HydrostaticForce(
        x=force * wave_influence.gradient_x,
        y=force * wave_influence.gradient_y,
        z=force), \
            HYDROSTATIC_EFF_Y * sin(pitch + atan(wave_influence.gradient_x)), \
            HYDROSTATIC_EFF_X * -sin(roll - atan(wave_influence.gradient_y)),


def calculate_damping(vel_x, vel_y, vel_z, roll_rate, pitch_rate, yaw_rate):
    ''' Calculate the damping. 
    
    param vel_x:        The velocity along the x-axis           [m/s]  
    param vel_y:        The velocity along the y-axis           [m/s]  
    param vel_z:        The velocity along the z-axis           [m/s]  
    param roll_rate:    The rate of change to the roll angle    [radians/s]
    param pitch_rate:   The rate of change to the pitch angle   [radians/s]
    param yaw_rate:     The rate of change to the yaw angle     [radians/s]

    return: The amount of damping applied to the boat
    '''
    return Damping(
        x=DAMPING_INVARIANT_X * vel_x,
        y=DAMPING_INVARIANT_Y * vel_y,
        z=DAMPING_INVARIANT_Z * vel_z,
        roll=DAMPING_INVARIANT_ROLL * roll_rate,
        pitch=DAMPING_INVARIANT_PITCH * pitch_rate,
        yaw=DAMPING_INVARIANT_YAW * yaw_rate)

RUDDER_STATE, SAIL_STATE = 12, 13
actor_dynamics = True

DISTANCE_COG_KEEL_MIDDLE = DISTANCE_COG_KEEL_PRESSURE_POINT - .7

def solve(time, boat):
    t1 = perf_counter()

    ''' Solve the ode for the given state, time and environment. '''
    # State unpacking
    # pylint: disable = C0326
    pos_x,     pos_y,      pos_z    = boat[POS_X     : POS_Z    + 1]
    roll,      pitch,      yaw      = boat[ROLL      : YAW      + 1]
    vel_x,     vel_y,      vel_z    = boat[VEL_X     : VEL_Z    + 1]
    roll_rate, pitch_rate, yaw_rate = boat[ROLL_RATE : YAW_RATE + 1]
    if actor_dynamics:
        rudder_angle, sail_angle = boat[RUDDER_STATE: SAIL_STATE + 1]
    # environment unpacking
        sail_angle_reference   = environment[SAIL_ANGLE]
        rudder_angle_reference = environment[RUDDER_ANGLE]
    else:
        sail_angle   = environment[SAIL_ANGLE]
        rudder_angle = environment[RUDDER_ANGLE]
    
    wave         = environment[WAVE]
    true_wind    = environment[TRUE_WIND]
    water_current = environment[WATER_CURRENT]
    
    # Water current relative velocity (boat velocity relative to water)
    vel_x_rel = vel_x - water_current.x
    vel_y_rel = vel_y - water_current.y
    
    # For force calulations needed values
    speed             = sqrt(vel_x_rel**2 + vel_y_rel**2)# + vel_z**2)
    wave_influence    = calculate_wave_influence(pos_x, pos_y, yaw, wave, time)

    #print(wave_influence)
    apparent_wind     = calculate_apparent_wind(yaw, vel_x_rel, vel_y_rel, true_wind, roll)

    # sail angle is determined from rope length and wind direction
    true_sail_angle = np.sign(apparent_wind.angle) * abs(sail_angle)
    
    # Force calculation
    damping           = calculate_damping(vel_x, vel_y, vel_z, roll_rate, pitch_rate, yaw_rate)
    hydrostatic_force, x_hs, y_hs = calculate_hydrostatic_force(pos_z, roll, pitch, wave_influence)
    
    wave_impedance    = calculate_wave_impedance(vel_x_rel, speed)
    #print(f"Wave impedance: {wave_impedance}")
    rudder_force      = calculate_rudder_force(speed, rudder_angle)
    lateral_force, lateral_separation     = calculate_lateral_force(vel_x_rel, vel_y_rel, roll, speed)
    #lateral_separation = 0
    sail_force        = calculate_sail_force(roll, apparent_wind, true_sail_angle)

    # Calculate changes
    delta_pos_x = vel_x * cos(yaw) - vel_y * sin(yaw)
    delta_pos_y = vel_y * cos(yaw) + vel_x * sin(yaw)
    delta_pos_z = vel_z
    delta_roll  = roll_rate
    delta_pitch = pitch_rate * cos(roll) - yaw_rate * sin(roll)
    delta_yaw   = yaw_rate * cos(roll) + pitch_rate * sin(roll)
    
    #print(hydrostatic_force,x_hs,y_hs)
    delta_vel_x = delta_yaw * vel_y + (sail_force.x + lateral_force.x + rudder_force.x + damping.x + wave_impedance + hydrostatic_force.x) / MASS
     
    delta_vel_y = -delta_yaw * vel_x + \
                  ((sail_force.y + lateral_force.y + rudder_force.y) * cos(roll) + \
                  hydrostatic_force.y + \
                   damping.y) / MASS

    delta_vel_z = ((sail_force.y + lateral_force.y + rudder_force.y) * sin(roll) + \
                  hydrostatic_force.z - GRAVITY_FORCE + damping.z) / MASS
                   #MASS * GRAVITY + damping.z) / MASS
    

    delta_roll_rate  = (hydrostatic_force.z * y_hs
                        - sail_force.y * SAIL_PRESSURE_POINT_HEIGHT
                        + damping.roll) / MOI_X

    delta_pitch_rate = (sail_force.x * SAIL_PRESSURE_POINT_HEIGHT
                        - hydrostatic_force.z * x_hs * cos(roll)
                        + damping.pitch
                        - (MOI_X - MOI_Z) * roll_rate * yaw_rate) / MOI_Y
    
    delta_yaw_rate   = (damping.yaw
                        #+ hydrostatic_force.z * hydrostatic_force.x * sin(roll)
                        - rudder_force.y * DISTANCE_COG_RUDDER
                        + sail_force.y * DISTANCE_COG_SAIL_PRESSURE_POINT
                        + sail_force.x * sin(true_sail_angle) * DISTANCE_MAST_SAIL_PRESSURE_POINT
                        + lateral_force.y * (DISTANCE_COG_KEEL_PRESSURE_POINT * (1-lateral_separation)\
                                            + DISTANCE_COG_KEEL_MIDDLE * lateral_separation))/ MOI_Z
    
    if actor_dynamics:
        # actor dynamics
        delta_rudder = - 2 * (rudder_angle - rudder_angle_reference)
        max_rudder_speed = pi/30
        #if delta_rudder > max_rudder_speed:
            #print delta_rudder, max_rudder_speed
        delta_rudder = np.clip(delta_rudder, -max_rudder_speed, max_rudder_speed)
        
        
        delta_sail = - .1 * (sail_angle - sail_angle_reference)
        max_sail_speed = pi/10
        delta_sail = np.clip(delta_sail, -max_sail_speed, max_sail_speed)
                           
                           
    
    delta = np.array(
        [delta_pos_x,     delta_pos_y,      delta_pos_z,
         delta_roll,      delta_pitch,      delta_yaw,
         delta_vel_x,     delta_vel_y,      delta_vel_z,
         delta_roll_rate, delta_pitch_rate, delta_yaw_rate])
    if actor_dynamics:
        delta = np.concatenate((delta, [
         delta_rudder, delta_sail]))
    return delta


###################################################################################################
# Simulation parameters
STEPSIZE  = param_dict['simulator']['stepper']['stepsize']
CLOCKRATE = param_dict['simulator']['stepper']['clockrate']


###################################################################################################
# Simulation state
INITIAL_WIND_STRENGTH  = param_dict['simulator']['initial']['wind_strength']
INITIAL_WIND_DIRECTION = param_dict['simulator']['initial']['wind_direction']
INITIAL_WAVE_DIRECTION = param_dict['simulator']['initial']['wave_direction']
INITIAL_WAVE_LENGTH    = param_dict['simulator']['initial']['wave_length']
INITIAL_WAVE_AMPLITUDE = param_dict['simulator']['initial']['wave_amplitude']
INITIAL_SAIL_ANGLE     = param_dict['simulator']['initial']['sail_angle']
INITIAL_RUDDER_ANGLE   = param_dict['simulator']['initial']['rudder_angle']
    
state       = initial_state()
INITIAL_WATER_CURRENT_SPEED = param_dict['simulator']['initial'].get('water_current_speed', 0.0)
INITIAL_WATER_CURRENT_DIRECTION = param_dict['simulator']['initial'].get('water_current_direction', 0.0)
environment = [INITIAL_SAIL_ANGLE,
               INITIAL_RUDDER_ANGLE,
               TrueWind(INITIAL_WIND_STRENGTH * cos(radians(INITIAL_WIND_DIRECTION)),
                        INITIAL_WIND_STRENGTH * sin(radians(INITIAL_WIND_DIRECTION)),
                        INITIAL_WIND_STRENGTH,
                        INITIAL_WIND_DIRECTION),
            Wave(direction=INITIAL_WAVE_DIRECTION,
                length=INITIAL_WAVE_LENGTH,
                amplitude=INITIAL_WAVE_AMPLITUDE),
            # obstacles: list of Obstacle_Object instances or SimpleObstacle entries
            [],
            # water current (x, y, speed, direction)
            namedtuple('WaterCurrent', 'x, y, speed, direction')(
                INITIAL_WATER_CURRENT_SPEED * cos(radians(INITIAL_WATER_CURRENT_DIRECTION)),
                INITIAL_WATER_CURRENT_SPEED * sin(radians(INITIAL_WATER_CURRENT_DIRECTION)),
                INITIAL_WATER_CURRENT_SPEED,
                INITIAL_WATER_CURRENT_DIRECTION)]


def sync_physics_environment(src) -> None:
    """
    Copy runtime environment into the module-level ``environment`` used by ``solve()``.

    ``run.simulate`` and helpers may pass a separate list; the ODE always reads
    ``simulation.environment``. Call this before each physics step so actuators,
    wind, waves, and current match the controller.
    """
    environment[SAIL_ANGLE] = src[SAIL_ANGLE]
    environment[RUDDER_ANGLE] = src[RUDDER_ANGLE]
    environment[TRUE_WIND] = src[TRUE_WIND]
    environment[WAVE] = src[WAVE]
    environment[WATER_CURRENT] = src[WATER_CURRENT]


###################################################################################################
# Simulate for a given timestep 
def step(event):
    ''' Evaluate the new state. '''
    now = np.Time.now().to_sec()
    end = now + 0.1
    global state # pylint: disable = W0603, C0103
    state = ode(solve).set_integrator('dopri5', nsteps=1000).set_initial_value(state, 0).integrate(STEPSIZE)

    if state[YAW] < -2 * pi:
        state[YAW] += 2 * pi
    elif state[YAW] > 2 * pi:
        state[YAW] -= 2 * pi
