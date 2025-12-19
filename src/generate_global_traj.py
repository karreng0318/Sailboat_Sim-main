import numpy as np
from scipy.interpolate import make_interp_spline, splprep, splev
import matplotlib.pyplot as plt
from trajectory import*
import math




def generate_global_trajectory(P1= [0.0, 0.0],P2= [100.0, 110.0],P3=[300.0, 330.0],P4=[550.0, 450.0],P5=[600.0, 570.0],P6=[700.0, 550.0], P7=[900.0, 750.0],N = 10000):
    Path_Selected = 1 ### Change this value to select different paths (1 to 4)
    match Path_Selected:
        case 1:
            P1= [0.0, 0.0]
            P2= [100.0, 110.0]
            P3=[300.0, 330.0]
            P4=[550.0, 450.0]
            P5=[600.0, 570.0]
            P6=[700.0, 550.0]
            P7=[900.0, 750.0]
        case 2:
            P1= [0.0, 0.0]
            P2= [150.0, -100.0]
            P3=[350.0, -150.0]
            P4=[550.0, -100.0]
            P5=[750.0, 0.0]
            P6=[950.0, 60.0]
            P7=[1150.0, 100.0]
        case 3:
            P1= [0.0, 0.0]
            P2= [100.0, 0.0]
            P3=[300.0, 0.0]
            P4=[500.0, 0.0]
            P5=[700.0, 0.0]
            P6=[900.0, 0.0]
            P7=[1100.0, 0.0]
        case 4:
            P1= [0.0, 0.0]
            P2= [300.0, 200.0]
            P3=[600.0, 140.0]
            P4=[900.0, 20.0]
            P5=[1200.0, 0.0]
            P6=[1500.0, 20.0]
            P7=[1800.0, 40.0]
        case _:
            P1= [0.0, 0.0]
            P2= [100.0, 110.0]
            P3=[300.0, 330.0]
            P4=[550.0, 450.0]
            P5=[600.0, 570.0]
            P6=[700.0, 550.0]
            P7=[900.0, 750.0]
    X = np.array([ P1[0], P2[0], P3[0],P4[0], P5[0], P6[0],P7[0]])*0.8
    Y = np.array([P1[1], P2[1], P3[1], P4[1], P5[1], P6[1],P7[1]])*0.8
    #Sp = make_interp_spline(X, Y, k=3)  # B-spline object
    #X_new = np.linspace(X.min(), X.max(), N)
    #Y_new = Sp(X_new)

    tck, u = splprep([X, Y], s=20) # s=0 for interpolation (passing through all points)
    # Example implementation: a simple straight line trajectory
    u_new = np.linspace(u.min(), u.max(), N) # 1000 points for a smooth curve
    X_new, Y_new = splev(u_new, tck)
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