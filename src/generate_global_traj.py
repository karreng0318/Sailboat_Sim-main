import numpy as np
from scipy.interpolate import make_interp_spline
import matplotlib.pyplot as plt
from trajectory import*
import math



def generate_global_trajectory(P1= [0.0, 0.0],P2= [1000.0, 50.0],P3=[1500.0, 75.0],P4=[1750.0, 250.0],P5=[2000.0, 50.0],P6=[2500.0, 0.0], N = 10000):
    X = np.array([ P1[0], P2[0], P3[0], P4[0], P5[0], P6[0]])*0.5
    Y = np.array([P1[1], P2[1], P3[1], P4[1], P5[1], P6[1]])*0.5
    Sp = make_interp_spline(X, Y, k=3)  # B-spline object
    X_new = np.linspace(X.min(), X.max(), N)
    Y_new = Sp(X_new)
    # Example implementation: a simple straight line trajectory
    trajectory = []
    for i in range(N):
        waypoint = (X_new[i], Y_new[i])
        trajectory.append(waypoint)
    """
    for i in range(N):
        waypoint = (X_new[N-1-i], -Y_new[N-1-i])
        trajectory.append(waypoint)"""
    
    return trajectory,X,Y

if __name__ == "__main__":
    traj,X,Y = generate_global_trajectory()
    X_t = []
    Y_t = []
    for point in traj:
        X_t.append(point[0])
        Y_t.append(point[1])


    plt.plot(X_t, Y_t, label='Trajectory')
    plt.scatter(X, Y, color='red', label='Control Points')
    plt.legend()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Generated Global Trajectory')
    plt.show()