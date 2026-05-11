"""
Linearization of the sailboat for MPC / analysis.

**Trajectory comparison vs `simulation.solve` (e.g. from `run.py`):** use
`linearize_systems.integrate_partial_linear_trajectory`, which Euler-integrates the
hybrid RHS `solve_partial_linear` with anchor `(x_k, u_k)`. Do **not** propagate with
`(I + dt A) x + dt B u` unless `x` and `u` are *deviations* from the trim point;
that discrete form was incorrect for absolute states and caused blow-up / NaNs.

`linearize_sailboat_dynamics` builds A, B by finite differences on the hybrid field
(for Jacobian-based MPC or analysis). `lti_helpers.EulerLTI` holds (A,B,dt) for
Euler stepping — **not** the same as the hybrid field in `linearize_systems`.
"""

import numpy as np
from lti_helpers import EulerLTI, is_controllable, is_observable
from typing import Tuple, Optional
import yaml
import math
from collections import namedtuple

import os

# Load configuration
config_path = os.path.join(os.path.dirname(__file__), 'sim_params_config.yaml')
try:
    with open(config_path, 'r') as f:
        param_dict = yaml.load(f, Loader=yaml.SafeLoader)
except FileNotFoundError:
    raise FileNotFoundError(f"Could not find sim_params_config.yaml at {config_path}")

# Import key parameters
BOAT_LENGTH = param_dict['boat']['length']
MASS = param_dict['boat']['mass']
LATERAL_AREA = param_dict['boat']['lateral_area']
WATERLINE_AREA = param_dict['boat']['waterline_area']
HEIGHT_BOUYANCY = param_dict['boat']['height_bouyancy']
GEOMETRICAL_MOI_X = param_dict['boat']['geometrical_moi_x']
GEOMETRICAL_MOI_Y = param_dict['boat']['geometrical_moi_y']
MOI_X = param_dict['boat']['moi_x']
MOI_Y = param_dict['boat']['moi_y']
MOI_Z = param_dict['boat']['moi_z']
DISTANCE_COG_RUDDER = param_dict['boat']['distance_cog_rudder']
DISTANCE_COG_SAIL_PRESSURE_POINT = param_dict['boat']['distance_cog_sail_pressure_point']
DISTANCE_COG_KEEL_PRESSURE_POINT = param_dict['boat']['distance_cog_keel_pressure_point']
DISTANCE_MAST_SAIL_PRESSURE_POINT = param_dict['boat']['distance_mast_sail_pressure_point']
SAIL_AREA = param_dict['boat']['sail']['area']
SAIL_STRETCHING = param_dict['boat']['sail']['stretching']
RUDDER_BLADE_AREA = param_dict['boat']['rudder']['area']
RUDDER_STRETCHING = param_dict['boat']['rudder']['stretching']
ALONG_DAMPING = param_dict['boat']['along_damping']
TRANSVERSE_DAMPING = param_dict['boat']['transverse_damping']
YAW_TIMECONSTANT = param_dict['boat']['yaw_timeconstant']
WATER_DENSITY = param_dict['environment']['water_density']
AIR_DENSITY = param_dict['environment']['air_density']
GRAVITY = param_dict['environment']['gravity']

# State indices
POS_X, POS_Y, POS_Z = 0, 1, 2
ROLL, PITCH, YAW = 3, 4, 5
VEL_X, VEL_Y, VEL_Z = 6, 7, 8
ROLL_RATE, PITCH_RATE, YAW_RATE = 9, 10, 11
RUDDER_STATE, SAIL_STATE = 12, 13

# Environment indices
SAIL_ANGLE, RUDDER_ANGLE, TRUE_WIND, WAVE, OBSTACLES, WATER_CURRENT = range(6)

import simulation
from simulation import solve
from linearize_systems import solve_partial_linear

def load_config():
    """Load simulation configuration."""
    config_path = 'sim_params_config.yaml'
    with open(config_path, 'r') as f:
        return yaml.load(f, Loader=yaml.SafeLoader)

def create_casadi_dynamics():
    """
    Placeholder for CasADi symbolic representation (not used without CasADi).
    """
    raise ImportError("CasADi not available")

def linearize_sailboat_dynamics(x_eq: np.ndarray,
                               u_eq: np.ndarray,
                               eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Linearize the full nonlinear sailboat dynamics around an operating point.

    Args:
        x_eq: Operating point state vector (14,)
        u_eq: Operating point input vector (2,)
        eps: Perturbation size for numerical differentiation

    Returns:
        A: State matrix (14, 14)
        B: Input matrix (14, 2)
    """

    n_states = 14
    n_inputs = 2

    A = np.zeros((n_states, n_states))
    B = np.zeros((n_states, n_inputs))

    # Store original environment
    original_env = list(simulation.environment)

    for i in range(n_states):
        x_plus = x_eq.copy()
        x_minus = x_eq.copy()
        x_plus[i] += eps
        x_minus[i] -= eps

        set_environment_from_inputs(u_eq)

        f_plus = solve_partial_linear(0, x_plus, x_eq, u_eq)
        f_minus = solve_partial_linear(0, x_minus, x_eq, u_eq)

        A[:, i] = (f_plus - f_minus) / (2 * eps)

    for j in range(n_inputs):
        u_plus = u_eq.copy()
        u_minus = u_eq.copy()
        u_plus[j] += eps
        u_minus[j] -= eps

        set_environment_from_inputs(u_plus)
        f_plus = solve_partial_linear(0, x_eq, x_eq, u_eq)

        set_environment_from_inputs(u_minus)
        f_minus = solve_partial_linear(0, x_eq, x_eq, u_eq)

        B[:, j] = (f_plus - f_minus) / (2 * eps)

    # Restore original environment
    for idx, item in enumerate(original_env):
        simulation.environment[idx] = item

    A = np.nan_to_num(A, nan=0.0, posinf=1e6, neginf=-1e6)
    B = np.nan_to_num(B, nan=0.0, posinf=1e6, neginf=-1e6)
    return A, B

def linearize_numerically(x_eq: np.ndarray,
                         u_eq: np.ndarray,
                         eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Numerical linearization using finite differences.
    This is now the main linearization method.
    """
    return linearize_sailboat_dynamics(x_eq, u_eq, eps)

def set_environment_from_inputs(u: np.ndarray):
    """Set the global environment variables based on input vector."""
    simulation.environment[SAIL_ANGLE] = u[1]   # sail_angle_reference
    simulation.environment[RUDDER_ANGLE] = u[0] # rudder_angle_reference

def create_linearized_sailboat_system(x_eq: Optional[np.ndarray] = None,
                                     u_eq: Optional[np.ndarray] = None,
                                     dt: float = 0.1) -> EulerLTI:
    """
    Build EulerLTI(A, B, dt) from finite-difference Jacobians of the hybrid RHS.

    predict_trajectory uses x[k+1]=x[k]+dt*(A@x+B@u), which is only consistent with
    Jacobian linearization if x,u are interpreted as deviations from trim — see
    `linearize_systems` module docstring.
    """
    if x_eq is None:
        # Default equilibrium point (straight ahead, no motion)
        x_eq = np.zeros(14)
        x_eq[ROLL] = 0.0      # roll
        x_eq[PITCH] = 0.0     # pitch
        x_eq[YAW] = 0.0       # yaw
        # Other states are zero

    if u_eq is None:
        # Use small rudder deflection for better linearization
        u_eq = np.array([0.1, 0.0])    # [rudder_cmd, sail_cmd]

    A, B = linearize_sailboat_dynamics(x_eq, u_eq)
    return EulerLTI(A=A, B=B, dt=dt)

def analyze_linearized_system(sys: EulerLTI):
    """
    Analyze the properties of the linearized system.
    """
    n = sys.n_states
    C = np.eye(n)
    print("\nLinearized Sailboat System Analysis")
    print("=" * 40)
    print(f"States: {sys.n_states}")
    print(f"Inputs: {sys.n_inputs}")

    print(f"\nControllable: {is_controllable(sys.A, sys.B)}")
    print(f"Observable: {is_observable(sys.A, C)}")

    eigenvals = np.linalg.eigvals(sys.A)
    print(f"\nEigenvalues (continuous-time):")
    for i, ev in enumerate(eigenvals):
        print(f"  {ev:.6f}")

    stable = np.all(np.real(eigenvals) <= 0)
    print(f"\nSystem is {'stable' if stable else 'unstable'}")

    print(f"\nB matrix (input matrix):")
    print(sys.B)

    return eigenvals

def compare_linear_vs_nonlinear(x0: np.ndarray,
                               u_sequence: np.ndarray,
                               dt: float = 0.1):
    """
    Compare linearized vs nonlinear system response.
    """
    print("Comparing linearized vs nonlinear sailboat dynamics...")

    # Create linearized system
    linear_sys = create_linearized_sailboat_system(x0, u_sequence[:, 0], dt)

    # Simulate nonlinear system
    nonlinear_states = [x0.copy()]
    current_state = x0.copy()

    for k in range(u_sequence.shape[1]):
        # Update environment with current inputs
        global environment
        environment[SAIL_ANGLE] = u_sequence[1, k]
        environment[RUDDER_ANGLE] = u_sequence[0, k]

        # Step nonlinear simulation
        delta = solve(0, current_state)
        current_state = current_state + dt * delta
        nonlinear_states.append(current_state.copy())

    nonlinear_trajectory = np.array(nonlinear_states).T

    # Simulate linear system
    linear_trajectory = linear_sys.predict_trajectory(x0, u_sequence)

    return nonlinear_trajectory, linear_trajectory

if __name__ == "__main__":
    print("Linearizing Full Nonlinear Sailboat System")
    print("=" * 50)

    # Create linearized system
    sailboat_linear = create_linearized_sailboat_system()

    # Analyze the system
    eigenvals = analyze_linearized_system(sailboat_linear)

    # Test with a simple input sequence
    print("\nTesting with sample input sequence...")
    n_steps = 50
    t = np.arange(n_steps) * 0.1

    # Simple input: small rudder deflection
    u_sequence = np.zeros((2, n_steps))
    u_sequence[0, 10:30] = 0.1  # rudder command

    # Initial state
    x0 = np.zeros(14)

    # Compare responses
    try:
        nonlinear_traj, linear_traj = compare_linear_vs_nonlinear(x0, u_sequence)

        print("Comparison completed!")
        print(f"Nonlinear trajectory shape: {nonlinear_traj.shape}")
        print(f"Linear trajectory shape: {linear_traj.shape}")

        # Print some key differences
        print("\nFinal state differences:")
        state_names = ['PX', 'PY', 'PZ', 'Roll', 'Pitch', 'Yaw', 'VX', 'VY', 'VZ', 'RollRate', 'PitchRate', 'YawRate', 'Rudder', 'Sail']
        for i, name in enumerate(state_names):
            nl_final = nonlinear_traj[i, -1]
            lin_final = linear_traj[i, -1]
            diff = nl_final - lin_final
            print(f"{name:10s}: Nonlinear={nl_final:8.4f}, Linear={lin_final:8.4f}, Diff={diff:8.4f}")

    except Exception as e:
        print(f"Error in comparison: {e}")
        print("This may be due to environment variable issues in the solve function.")