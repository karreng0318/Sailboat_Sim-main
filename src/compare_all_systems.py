"""
Comparison of Two Linear Sailboat System Representations.

This script compares:
1. Simplified Linear Sailboat Model (8 states) - Matrix-based
2. Linearized Full System (14 states) - Numerically linearized

Both systems are tested with the same input sequence.
"""

import numpy as np
import matplotlib.pyplot as plt
from lti_helpers import toy_sailboat_8state_system
from linearize_sailboat import create_linearized_sailboat_system
# from simulation import *  # Not needed for linear system comparison
import yaml

def load_simulation_config():
    """Load simulation parameters."""
    import os
    config_path = os.path.join(os.path.dirname(__file__), 'sim_params_config.yaml')
    with open(config_path, 'r') as f:
        return yaml.load(f, Loader=yaml.SafeLoader)

def create_input_sequence(n_steps=100, dt=0.1):
    """
    Create a test input sequence for rudder and sail commands.
    """
    t = np.arange(n_steps) * dt

    # Create more interesting input patterns
    rudder_cmd = np.zeros_like(t)
    rudder_cmd[10:30] = 0.2 * np.sin(2 * np.pi * 0.1 * t[10:30])  # Oscillatory rudder
    rudder_cmd[40:60] = -0.3  # Step rudder
    rudder_cmd[70:90] = 0.1 * (t[70:90] - t[70])  # Ramp rudder

    sail_cmd = np.zeros_like(t)
    sail_cmd[15:35] = 0.4  # Sail step
    sail_cmd[45:65] = -0.2 * np.sin(2 * np.pi * 0.15 * t[45:65])  # Oscillatory sail
    sail_cmd[75:95] = 0.3  # Final sail step

    return np.array([rudder_cmd, sail_cmd])

def run_nonlinear_simulation(u_sequence, dt=0.1):
    """
    Nonlinear simulation removed - not needed for linear system comparison.
    """
    raise NotImplementedError("Nonlinear simulation not implemented for this comparison")

def run_simplified_linear_simulation(u_sequence, dt=0.1):
    """
    Run the simplified 8-state linear sailboat model.
    """
    linear_sys = toy_sailboat_8state_system(dt=dt)

    # Initial state (8 states: px, py, yaw, vx, vy, yaw_rate, rudder, sail)
    x0 = np.zeros(8)

    # Run simulation
    return linear_sys.predict_trajectory(x0, u_sequence)

def run_linearized_full_simulation(u_sequence, dt=0.1):
    """
    Run the linearized 14-state system.
    """
    # Create linearized full system
    linear_sys = create_linearized_sailboat_system(dt=dt)

    # Initial state (14 states)
    x0 = np.zeros(14)

    # Run simulation
    return linear_sys.predict_trajectory(x0, u_sequence)

def plot_comprehensive_comparison(nonlinear_states, simplified_states, linearized_states, u_sequence, dt=0.1):
    """
    Plot comparison of the two linear systems.
    (nonlinear_states parameter kept for compatibility but not used)
    """
    t_simplified = np.arange(simplified_states.shape[1]) * dt
    t_linearized = np.arange(linearized_states.shape[1]) * dt
    t_input = np.arange(u_sequence.shape[1]) * dt

    # State names for plotting
    full_state_names = [
        'Position X', 'Position Y', 'Position Z',
        'Roll', 'Pitch', 'Yaw',
        'Velocity X', 'Velocity Y', 'Velocity Z',
        'Roll Rate', 'Pitch Rate', 'Yaw Rate',
        'Rudder Angle', 'Sail Angle'
    ]

    simplified_state_names = [
        'Position X', 'Position Y', 'Yaw',
        'Velocity X', 'Velocity Y', 'Yaw Rate',
        'Rudder Angle', 'Sail Angle'
    ]

    # Create subplots - focus on the 8 states that both systems share
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    # Plot each of the 8 shared states
    for i in range(8):
        ax = axes[i]

        # Plot simplified linear (8 states)
        ax.plot(t_simplified, simplified_states[i, :], 'r-', label='Simplified Linear (8-state)', linewidth=2)

        # Plot linearized full (14 states) - interpolate to same time grid
        ax.plot(t_linearized, linearized_states[i, :], 'g--', label='Linearized Full (14-state)', linewidth=2)

        ax.set_title(full_state_names[i])
        ax.set_xlabel('Time [s]')
        ax.grid(True, alpha=0.3)
        if i == 0:  # Only add legend to first plot
            ax.legend(loc='upper left', fontsize=8)

    plt.tight_layout()
    plt.savefig('linear_systems_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Plot inputs
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    ax1.plot(t_input, u_sequence[0, :], 'k-', linewidth=2, label='Rudder Command')
    ax1.set_title('Control Inputs', fontsize=14)
    ax1.set_ylabel('Rudder Command [rad]')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(t_input, u_sequence[1, :], 'k-', linewidth=2, label='Sail Command')
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('Sail Command [rad]')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig('control_inputs_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Plot errors between the two linear systems
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i in range(8):
        ax = axes[i]

        # Error between simplified and linearized full
        error = linearized_states[i, :] - simplified_states[i, :]

        ax.plot(t_linearized, error, 'b-', label='Linearized - Simplified', linewidth=1.5)

        ax.set_title(f'{full_state_names[i]} Error')
        ax.set_xlabel('Time [s]')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        # Add RMS error
        rms_error = np.sqrt(np.mean(error**2))
        ax.text(0.02, 0.98, f'RMS: {rms_error:.4f}',
                transform=ax.transAxes, verticalalignment='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig('linear_systems_errors.png', dpi=150, bbox_inches='tight')
    plt.show()

def print_system_comparison_stats(nonlinear_states, simplified_states, linearized_states, dt=0.1):
    """
    Print statistical comparison between the two linear systems.
    """
    print("\n" + "="*80)
    print("LINEAR SYSTEM COMPARISON STATISTICS")
    print("="*80)
    print("Comparing Simplified Linear (8 states) vs Linearized Full (14 states)")
    print("="*80)

    state_names = [
        'PX', 'PY', 'PZ', 'Roll', 'Pitch', 'Yaw',
        'VX', 'VY', 'VZ', 'RollRate', 'PitchRate', 'YawRate',
        'Rudder', 'Sail'
    ]

    print("<15")
    print("-" * 80)

    for i in range(8):  # Only compare the 8 shared states
        simplified_final = simplified_states[i, -1]
        linearized_final = linearized_states[i, -1]
        error = linearized_final - simplified_final

        print("<15")

    # Overall RMS errors between the two linear systems
    print("\nOVERALL RMS ERRORS:")
    print("-" * 40)
    print("Comparing Linearized Full vs Simplified Linear (first 8 states)")

    rms_errors = []
    for i in range(8):
        error = linearized_states[i, :] - simplified_states[i, :]
        rms_errors.append(np.sqrt(np.mean(error**2)))

    print(f"Average RMS error (first 8 states): {np.mean(rms_errors):.4f}")

    # Individual RMS errors
    print("\nIndividual RMS errors:")
    for i, name in enumerate(state_names[:8]):
        error = linearized_states[i, :] - simplified_states[i, :]
        rms_error = np.sqrt(np.mean(error**2))
        print(".4f")

def main():
    """Main comparison function."""
    print("Comparison of Two Linear Sailboat System Representations")
    print("=" * 80)
    print("1. Simplified Linear Sailboat Model (8 states) - Matrix-based")
    print("2. Linearized Full System (14 states) - Numerically linearized")
    print("=" * 80)

    # Parameters
    dt = 0.1
    n_steps = 200  # 20 seconds total simulation time

    # Create input sequence
    print("Creating test input sequence...")
    u_sequence = create_input_sequence(n_steps, dt)
    print(f"Input sequence shape: {u_sequence.shape}")

    # Run the two linear simulations
    print("Running Simplified Linear Simulation...")
    simplified_states = run_simplified_linear_simulation(u_sequence, dt)
    print(f"Simplified linear states shape: {simplified_states.shape}")

    print("Running Linearized Full Simulation...")
    linearized_states = run_linearized_full_simulation(u_sequence, dt)
    print(f"Linearized full states shape: {linearized_states.shape}")

    # Plot comprehensive comparison
    print("Generating comparison plots...")
    # Pass None for nonlinear_states since we're not using it
    plot_comprehensive_comparison(None, simplified_states, linearized_states, u_sequence, dt)

    # Print statistics
    print_system_comparison_stats(None, simplified_states, linearized_states, dt)

    print("\n" + "="*80)
    print("COMPARISON COMPLETE")
    print("="*80)
    print("Plots saved as:")
    print("  - linear_systems_comparison.png (state trajectories)")
    print("  - control_inputs_comparison.png (input commands)")
    print("  - linear_systems_errors.png (error analysis)")
    print("\nKey Insights:")
    print("• Simplified Linear: Fast approximation, good for basic control")
    print("• Linearized Full: More accurate, better for advanced control")
    print("• Both systems are matrix-based and don't require CasADi")

if __name__ == "__main__":
    main()