#!/usr/bin/env python3
"""Test the MPC implementation with a simple scenario."""

import numpy as np
import matplotlib.pyplot as plt
from mpc_planner import SailboatMPC, MPCParams
import casadi as ca

def test_basic_mpc():
    """Test MPC with a simple path following scenario."""
    
    # Create MPC controller
    mpc_params = MPCParams(
        N=20,  # prediction horizon
        dt=0.1,  # timestep
        w_pos=1.0,  # position tracking weight
        w_heading=0.5,  # heading tracking weight
        w_rudder=0.1  # rudder rate weight
    )
    controller = SailboatMPC(mpc_params)
    
    # Test scenario parameters
    sim_time = 10.0  # simulation time [s]
    n_steps = int(sim_time / mpc_params.dt)
    
    # Initial state [x, y, z, roll, pitch, yaw, vx, vy, vz, wx, wy, wz]
    x0 = np.zeros(12)
    x0[0:2] = [-5, 0]  # start at (-5, 0)
    
    # Reference trajectory - circle
    t = np.linspace(0, sim_time, n_steps+1)
    radius = 5.0
    omega = 2*np.pi/sim_time  # one full circle
    x_ref = np.zeros((12, n_steps+1))
    x_ref[0,:] = radius * np.cos(omega*t)  # x position
    x_ref[1,:] = radius * np.sin(omega*t)  # y position
    x_ref[5,:] = omega*t + np.pi/2  # yaw reference
    
    # Environmental conditions
    wind = (5.0, np.pi/4)  # 5 m/s wind from NE
    sail_angle = np.pi/6  # fixed sail angle for test
    
    # Simulation loop
    x_history = np.zeros((12, n_steps+1))
    u_history = np.zeros(n_steps)
    x_history[:,0] = x0
    
    for i in range(n_steps):
        # Get control input
        rudder = controller.get_control(
            x_history[:,i],
            x_ref[:,i:i+mpc_params.N+1],
            wind,
            sail_angle
        )
        
        if rudder is None:
            print(f"MPC failed at step {i}")
            break
            
        u_history[i] = rudder
        
        # Simulate one step (simplified model for testing)
        x_next = x_history[:,i].copy()
        dt = mpc_params.dt
        
        # Simple kinematics for test
        v = 2.0  # constant speed for test
        x_next[0] += v * np.cos(x_next[5]) * dt  # x position
        x_next[1] += v * np.sin(x_next[5]) * dt  # y position
        x_next[5] += rudder * dt  # yaw
        x_next[6] = v * np.cos(x_next[5])  # vx
        x_next[7] = v * np.sin(x_next[5])  # vy
        
        x_history[:,i+1] = x_next
    
    # Plot results
    plt.figure(figsize=(15, 5))
    
    # Trajectory plot
    plt.subplot(121)
    plt.plot(x_ref[0,:], x_ref[1,:], 'g--', label='Reference')
    plt.plot(x_history[0,:], x_history[1,:], 'b-', label='Actual')
    plt.scatter(x0[0], x0[1], color='r', label='Start')
    plt.grid(True)
    plt.axis('equal')
    plt.legend()
    plt.title('Path Following')
    
    # Control input plot
    plt.subplot(122)
    plt.plot(t[:-1], np.rad2deg(u_history), 'r-', label='Rudder')
    plt.grid(True)
    plt.xlabel('Time [s]')
    plt.ylabel('Rudder Angle [deg]')
    plt.title('Control Input')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    test_basic_mpc()