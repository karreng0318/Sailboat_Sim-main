"""
Comparison between Nonlinear Sailboat Simulation and Linear Matrix System.

This script compares the response of the full nonlinear sailboat simulation
versus a linearized matrix-based model for the same input sequence.
"""

import numpy as np
import matplotlib.pyplot as plt
from lti_helpers import toy_sailboat_8state_system
from simulation import *
import yaml

def load_simulation_config():
    """Load simulation parameters."""
    config_path = 'sim_params_config.yaml'
    with open(config_path, 'r') as f:
        return yaml.load(f, Loader=yaml.SafeLoader)

def create_input_sequence(n_steps=100, dt=0.1):
    """
    Create a test input sequence for rudder and sail commands.

    Returns:
        u_sequence: (2, n_steps) array of [rudder_cmd, sail_cmd]
    """
    t = np.arange(n_steps) * dt

    # Create some interesting input patterns
    # Rudder: sinusoidal with some steps
    rudder_cmd = 0.3 * np.sin(0.5 * t) + 0.2 * (t > 5) - 0.2 * (t > 15)

    # Sail: step changes
    sail_cmd = np.zeros_like(t)
    sail_cmd[t > 10] = 0.5
    sail_cmd[t > 20] = -0.3
    sail_cmd[t > 30] = 0.2

    return np.array([rudder_cmd, sail_cmd])

def run_nonlinear_simulation(u_sequence, dt=0.1):
    """
    Run the full nonlinear sailboat simulation.

    Args:
        u_sequence: (2, n_steps) input sequence
        dt: timestep

    Returns:
        states: (14, n_steps+1) state trajectory
    """
    # Initialize simulation
    config = load_simulation_config()

    # Set up initial state (8 states for comparison with linear model)
    initial_state_full = initial_state()  # 12 states + 2 actuators = 14 total

    # Create environment with wind
    environment = [
        0.0,  # sail_angle (will be set by inputs)
        0.0,  # rudder_angle (will be set by inputs)
        TrueWind(
            config['simulator']['initial']['wind_strength'] * np.cos(np.radians(config['simulator']['initial']['wind_direction'])),
            config['simulator']['initial']['wind_strength'] * np.sin(np.radians(config['simulator']['initial']['wind_direction'])),
            config['simulator']['initial']['wind_strength'],
            config['simulator']['initial']['wind_direction']
        ),
        Wave(
            direction=config['simulator']['initial']['wave_direction'],
            length=config['simulator']['initial']['wave_length'],
            amplitude=config['simulator']['initial']['wave_amplitude']
        ),
        [],  # obstacles
        namedtuple('WaterCurrent', 'x y speed direction')(
            config['simulator']['initial'].get('water_current_speed', 0.0) * np.cos(np.radians(config['simulator']['initial'].get('water_current_direction', 0.0))),
            config['simulator']['initial'].get('water_current_speed', 0.0) * np.sin(np.radians(config['simulator']['initial'].get('water_current_direction', 0.0))),
            config['simulator']['initial'].get('water_current_speed', 0.0),
            config['simulator']['initial'].get('water_current_direction', 0.0)
        )
    ]

    # Run simulation
    states = [initial_state_full.copy()]
    current_state = initial_state_full.copy()

    for k in range(u_sequence.shape[1]):
        # Set control inputs
        environment[SAIL_ANGLE] = u_sequence[1, k]  # sail_cmd
        environment[RUDDER_ANGLE] = u_sequence[0, k]  # rudder_cmd

        # Step simulation
        delta = solve(0, current_state, environment)
        current_state = current_state + STEPSIZE * delta
        states.append(current_state.copy())

    return np.array(states).T  # (14, n_steps+1)

def run_linear_simulation(u_sequence, dt=0.1):
    """
    Run the linear matrix system simulation.

    Args:
        u_sequence: (2, n_steps) input sequence
        dt: timestep

    Returns:
        states: (8, n_steps+1) state trajectory
    """
    linear_sys = toy_sailboat_8state_system(dt=dt)

    # Initial state (8 states: px, py, yaw, vx, vy, yaw_rate, rudder, sail)
    x0 = np.zeros(8)

    # Run simulation
    return linear_sys.predict_trajectory(x0, u_sequence)

def plot_comparison(nonlinear_states, linear_states, u_sequence, dt=0.1):
    """
    Plot comparison between nonlinear and linear system responses.
    """
    t_nonlinear = np.arange(nonlinear_states.shape[1]) * STEPSIZE
    t_linear = np.arange(linear_states.shape[1]) * dt
    t_input = np.arange(u_sequence.shape[1]) * dt

    # State names for plotting
    state_names = ['Position X', 'Position Y', 'Yaw', 'Velocity X', 'Velocity Y',
                   'Yaw Rate', 'Rudder Angle', 'Sail Angle']

    fig, axes = plt.subplots(4, 2, figsize=(15, 12))
    axes = axes.flatten()

    for i in range(8):
        ax = axes[i]

        if i < 6:  # Position/velocity states from nonlinear model
            ax.plot(t_nonlinear, nonlinear_states[i, :], 'b-', label='Nonlinear', linewidth=2)
        else:  # Actuator states
            ax.plot(t_nonlinear, nonlinear_states[i+6, :], 'b-', label='Nonlinear', linewidth=2)

        ax.plot(t_linear, linear_states[i, :], 'r--', label='Linear', linewidth=2)
        ax.set_title(state_names[i])
        ax.set_xlabel('Time [s]')
        ax.grid(True)
        ax.legend()

    plt.tight_layout()
    plt.savefig('system_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Plot inputs
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))

    ax1.plot(t_input, u_sequence[0, :], 'g-', linewidth=2, label='Rudder Command')
    ax1.set_title('Control Inputs')
    ax1.set_ylabel('Rudder Command')
    ax1.grid(True)
    ax1.legend()

    ax2.plot(t_input, u_sequence[1, :], 'm-', linewidth=2, label='Sail Command')
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('Sail Command')
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plt.savefig('control_inputs.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Plot errors
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i in range(8):
        ax = axes[i]

        if i < 6:
            nonlinear_interp = np.interp(t_linear, t_nonlinear, nonlinear_states[i, :])
            error = linear_states[i, :] - nonlinear_interp
        else:
            nonlinear_interp = np.interp(t_linear, t_nonlinear, nonlinear_states[i+6, :])
            error = linear_states[i, :] - nonlinear_interp

        ax.plot(t_linear, error, 'k-', linewidth=1.5)
        ax.set_title(f'{state_names[i]} Error')
        ax.set_xlabel('Time [s]')
        ax.grid(True)

        # Add RMS error
        rms_error = np.sqrt(np.mean(error**2))
        ax.text(0.02, 0.98, f'RMS: {rms_error:.4f}',
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig('system_errors.png', dpi=150, bbox_inches='tight')
    plt.show()

def main():
    """Main comparison function."""
    print("Comparing Nonlinear vs Linear Sailboat System Response")
    print("=" * 60)

    # Parameters
    dt = 0.1
    n_steps = 100

    # Create input sequence
    print("Creating input sequence...")
    u_sequence = create_input_sequence(n_steps, dt)
    print(f"Input sequence shape: {u_sequence.shape}")

    # Run nonlinear simulation
    print("Running nonlinear simulation...")
    try:
        nonlinear_states = run_nonlinear_simulation(u_sequence, dt)
        print(f"Nonlinear states shape: {nonlinear_states.shape}")
    except Exception as e:
        print(f"Error in nonlinear simulation: {e}")
        return

    # Run linear simulation
    print("Running linear simulation...")
    linear_states = run_linear_simulation(u_sequence, dt)
    print(f"Linear states shape: {linear_states.shape}")

    # Plot comparison
    print("Plotting comparison...")
    plot_comparison(nonlinear_states, linear_states, u_sequence, dt)

    # Print some statistics
    print("\nComparison Statistics:")
    print("-" * 30)

    for i, name in enumerate(['PX', 'PY', 'Yaw', 'VX', 'VY', 'YawRate', 'Rudder', 'Sail']):
        if i < 6:
            nonlinear_final = nonlinear_states[i, -1]
            linear_final = linear_states[i, -1]
        else:
            nonlinear_final = nonlinear_states[i+6, -1]
            linear_final = linear_states[i, -1]

        error = linear_final - nonlinear_final
        print(f"{name:8s}: Nonlinear={nonlinear_final:8.4f}, Linear={linear_final:8.4f}, Error={error:8.4f}")

    print("\nPlots saved as 'system_comparison.png', 'control_inputs.png', and 'system_errors.png'")

if __name__ == "__main__":
    main()