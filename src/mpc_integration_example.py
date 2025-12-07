#!/usr/bin/env python3
"""
Integration example: Using TinyMPC with the sailboat simulator.

Shows how to wire mpc_tiny.py into run.py for actual path tracking.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulation import (
    initial_state, solve, 
    POS_X, POS_Y, YAW, VEL_X, VEL_Y, RUDDER_ANGLE, SAIL_ANGLE,
    ROLL, PITCH, ROLL_RATE, PITCH_RATE, YAW_RATE, VEL_Z, POS_Z,
)
from mpc_tiny import TinyMPC
from scipy.integrate import odeint
from numpy import pi


def main():
    """Integration test: MPC path tracking with actual simulator."""
    
    print("=" * 70)
    print("MPC Path Tracking Integration Test")
    print("=" * 70)
    
    # ---- Setup ----
    state = initial_state()
    state[VEL_X] = 2.0  # Initial forward speed
    mpc = TinyMPC(N=5, dt=0.1)
    
    # Reference trajectory (circle)
    angles = np.linspace(0, 2*np.pi, 100)
    traj = np.column_stack([100*np.cos(angles), 100*np.sin(angles)])
    
    print(f"\n✓ State initialized ({len(state)} variables)")
    print(f"  Initial position: ({state[POS_X]:.1f}, {state[POS_Y]:.1f})")
    print(f"  Initial heading: {np.degrees(state[YAW]):.1f}°")
    
    print(f"\n✓ MPC initialized (horizon={mpc.N}, dt={mpc.dt}s)")
    print(f"✓ Reference trajectory: {traj.shape[0]} waypoints, circle radius=100m")
    
    # ---- Simulation loop ----
    dt = 0.1
    num_steps = 100
    next_wp_idx = 0
    
    # Logging
    positions_x = [state[POS_X]]
    positions_y = [state[POS_Y]]
    headings = [state[YAW]]
    rudder_cmds = []
    
    print(f"\n{'Step':>5} {'Time':>8} {'X':>10} {'Y':>10} {'Heading':>10} {'Rudder':>8} {'Status':>10}")
    print("-" * 70)
    
    for step in range(num_steps):
        # ---- Prepare state for MPC ----
        # TinyMPC expects: [x, y, heading, speed]
        speed = np.sqrt(state[VEL_X]**2 + state[VEL_Y]**2 + 1e-6)
        mpc_state = np.array([state[POS_X], state[POS_Y], state[YAW], speed])
        
        # ---- Call MPC ----
        try:
            rudder_cmd, sail_cmd, success = mpc.solve(
                mpc_state, traj, next_wp_idx % len(traj)
            )
            status = "✓ MPC" if success else "✗ MPC"
        except Exception as e:
            print(f"\n✗ MPC error at step {step}: {str(e)[:50]}")
            rudder_cmd = 0.0
            sail_cmd = pi/4
            status = "✗ Error"
        
        # ---- Update environment ----
        # environment[RUDDER_ANGLE] = rudder_cmd
        # environment[SAIL_ANGLE] = sail_cmd
        # (In actual run.py, pass to simulation)
        
        # ---- Simulate boat dynamics ----
        # For demo: use simple update instead of full integrate
        # (In actual use: call integrator with updated environment)
        
        # Update velocity based on sail position FIRST
        state[VEL_X] = 2.0 + 0.5 * np.cos(sail_cmd)  # Base speed + sail effect
        state[VEL_Y] = 0.0  # No side velocity in simplified model
        
        # Then update kinematics
        state[POS_X] += state[VEL_X] * np.cos(state[YAW]) * dt
        state[POS_Y] += state[VEL_Y] * np.sin(state[YAW]) * dt
        state[YAW] += rudder_cmd * dt
        state[YAW] = np.arctan2(np.sin(state[YAW]), np.cos(state[YAW]))  # Normalize
        
        # Logging
        positions_x.append(state[POS_X])
        positions_y.append(state[POS_Y])
        headings.append(state[YAW])
        rudder_cmds.append(rudder_cmd)
        
        # Print every 25 steps
        if step % 25 == 0:
            print(f"{step:5d} {step*dt:8.2f} {state[POS_X]:10.2f} {state[POS_Y]:10.2f} "
                  f"{np.degrees(state[YAW]):10.1f} {np.degrees(rudder_cmd):8.1f} {status:>10}")
        
        # Update waypoint index
        next_wp_idx += 1
    
    print("-" * 70)
    
    # ---- Statistics ----
    positions_x = np.array(positions_x)
    positions_y = np.array(positions_y)
    positions = np.column_stack([positions_x, positions_y])
    
    # Distance to nearest waypoint at end
    final_pos = positions[-1]
    distances_to_traj = np.linalg.norm(traj - final_pos, axis=1)
    min_dist = np.min(distances_to_traj)
    
    # Path length
    diffs = np.diff(positions, axis=0)
    path_length = np.sum(np.linalg.norm(diffs, axis=1))
    
    print(f"\n✓ Simulation complete: {num_steps} steps, {num_steps*dt:.1f}s")
    print(f"  Final position: ({final_pos[0]:.1f}, {final_pos[1]:.1f})")
    print(f"  Distance to trajectory: {min_dist:.1f}m")
    print(f"  Path traveled: {path_length:.1f}m")
    print(f"  Max rudder angle: {np.degrees(np.max(np.abs(rudder_cmds))):.1f}°")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
