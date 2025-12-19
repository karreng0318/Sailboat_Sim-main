
from heading_controller import heading_controller
from generate_global_traj import generate_global_trajectory
from simulation import *
from obstacles import Obstacle_Object
import mpc_path_planner
try:
    from waves import JONSWAP
except Exception:
    JONSWAP = None
try:
    from gusts import GustGenerator
except Exception:
    GustGenerator = None
from numpy import *
import numpy as np
from gpu_backend import xp, to_cpu, to_gpu, HAS_CUPY
import builtins
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sail_angle import sail_angle
from time import perf_counter
from trajectory import*
import mpc_linear_from_yaml as mpc_yaml
import csv



deq = solve
len_wp = 5000*2
global_traj,_,_ = generate_global_trajectory()
visited = set()
def main():
    save=True
    #save=False
    
    scenario_1(save=save)
    visited = set()
    """scenario_0(save=save)"""
    
    plt.show()



def deq_sparse(time, state):
    # ignore pitch and heave oscillations (not really needed)
    diff = deq(time, state)
    diff[VEL_Z] = 0
    diff[PITCH_RATE] = 0
    diff[ROLL_RATE] = 0
    return diff
    

    
def init_data_arrays(n_states, N_steps, x0):
    x = zeros((n_states, N_steps+1))
    r = zeros(N_steps+1)
    sail = zeros(N_steps+1)
    t = zeros(N_steps+1)    
    x [:, 0] = x0
    
    ref_heading = zeros(N_steps+1)
    return x, t, r, sail, ref_heading

def init_integrator(x0, sampletime, sparse=False):
    # init integrator
    fun = deq if not sparse else deq_sparse
    integrator = ode(fun).set_integrator('dopri5')    
    integrator.set_initial_value(x0, 0)
    # init heading controller
    controller = heading_controller(sampletime, max_rudder_angle=85*pi/180)
    controller.calculate_controller_params(YAW_TIMECONSTANT)
    
    return integrator, controller

def scenario_1(save=False):
    n_states = 12
    if actor_dynamics:
        n_states = 14
    
    # Read wind and wave from YAML config
    try:
        wind_strength_cfg = param_dict['simulator']['initial'].get('wind_strength', 5.0)
        wind_direction_cfg = param_dict['simulator']['initial'].get('wind_direction', 90.0)
        # Convert wind direction from degrees to radians
        wind_direction_rad = wind_direction_cfg * pi / 180.0
        # Create wind vector: compute x, y from strength and direction
        wind_x = wind_strength_cfg * np.cos(wind_direction_rad)
        wind_y = wind_strength_cfg * np.sin(wind_direction_rad)
        wind = TrueWind(wind_x, wind_y, wind_strength_cfg, wind_direction_rad)
    except Exception:
        # Fallback if YAML not available
        wind = TrueWind(0, 5, 5, pi/2)
    
    # Set up environment
    environment[SAIL_ANGLE] = 0. /180 * pi
    environment[RUDDER_ANGLE] = 0
    
    # Read wave from YAML config
    try:
        wave_direction_cfg = param_dict['simulator']['initial'].get('wave_direction', 0.0)
        wave_length_cfg = param_dict['simulator']['initial'].get('wave_length', 2.0)
        wave_amplitude_cfg = param_dict['simulator']['initial'].get('wave_amplitude', 0.0)
        environment[WAVE] = Wave(wave_length_cfg, wave_direction_cfg, wave_amplitude_cfg)
    except Exception:
        environment[WAVE] = Wave(0.01, 0, 0)
    
    # Read water current from YAML config
    try:
        water_current_speed_cfg = param_dict['simulator']['initial'].get('water_current_speed', 0.0)
        water_current_direction_cfg = param_dict['simulator']['initial'].get('water_current_direction', 0.0)
        # Convert water current direction from degrees to radians
        water_current_direction_rad = water_current_direction_cfg * pi / 180.0
        # Create water current vector: compute x, y from speed and direction
        water_current_x = water_current_speed_cfg * np.cos(water_current_direction_rad)
        water_current_y = water_current_speed_cfg * np.sin(water_current_direction_rad)
        water_current = namedtuple('WaterCurrent', 'x, y, speed, direction')(
            water_current_x, water_current_y, water_current_speed_cfg, water_current_direction_rad)
        environment[WATER_CURRENT] = water_current
    except Exception:
        # Fallback: no current
        water_current = namedtuple('WaterCurrent', 'x, y, speed, direction')(0, 0, 0.0, 0.0)
        environment[WATER_CURRENT] = water_current
    # create an MPC tracker instance (use MPCConfig for clarity)
    # whether to also run the older mpc_path_planner (Opti-based). Disable by default to avoid solver noise.
    USE_OLD_MPC = False

    # Choose MPC backend: linear (old), linear-from-yaml, or nonlinear
    USE_LINEAR_MPC = True
    USE_LINEAR_FROM_YAML = True

    # Initialize MPC architecture:
    # Option: Use hierarchical MPC (nonlinear path planner + linear tracker)
    # or just use linear MPC tracker directly on global trajectory
    
    USE_HIERARCHICAL_MPC = False  # Set to True for nonlinear path planner, False for direct trajectory tracking
    
    # Path planner (only used if USE_HIERARCHICAL_MPC=True)
    path_planner = None
    planner_update_interval = 1.0
    
    if USE_HIERARCHICAL_MPC:
        # Level 1: Nonlinear MPC Path Planner
        from mpc_path_planner import path_planner as nlmpc_planner
        path_planner = nlmpc_planner
        # (planner_update_interval already set above)
    
    # Level 2: Linear MPC Trajectory Tracker (always used)
    mpc_tracker = mpc_yaml.LinearMPCFromYAML(
        mpc_yaml.LinearMPCConfig(horizon=50, dt=0.1)
    )

    sim_wave = True
    sim_obstacles = False

    if sim_obstacles:
        obs1 = Obstacle_Object(init_pos=(100.0, 50.0), init_vel=(0.0, 0.0), radius=50.0, type="Obj1", color=(255,0,0), acc=(0.0,-0.0))
        obs2 = Obstacle_Object(init_pos=(10.0, 10.0), init_vel=(.05, -0.05), radius=70.0, type="Obj2", color=(0,255,0), acc=(0.0,0.0))
        obs3 = Obstacle_Object(init_pos=(150.0, 150.0), init_vel=(0.0, 0.0), radius=60.0, type="Obj3", color=(0,0,255), acc=(0.0,0.0))
        obs4 = Obstacle_Object(init_pos=(250.0, 135.0), init_vel=(-0.1, -0.1), radius=20.0, type="Obj4", color=(125,125,0), acc=(0.0,0.0))
        obs5 = Obstacle_Object(init_pos=(450.0, 150.0), init_vel=(-0.1, 0.2), radius=15.0, type="Obj5", color=(240,25,25), acc=(0.0,0.0))
        obs6 = Obstacle_Object(init_pos=(35.0, 100.0), init_vel=(0.0, 0.0),radius=30.0, type="Obj6", color=(125,0,55), acc=(0.0,0.0))
        obs7 = Obstacle_Object(init_pos=(40.0, 70.0), init_vel=(0.0, 0.0), radius=40.0, type="Obj7", color=(100,120,0), acc=(0.0,0.0))
        obs8 = Obstacle_Object(init_pos=(350.0, 350.0), init_vel=(0.0, 0.0), radius=50.0, type="Obj8", color=(200,100,5), acc=(0.0,0.0))
        obstacles = [obs1, obs2, obs3, obs4, obs5, obs6, obs7, obs8]
        # store obstacles in the designated environment slot
        environment[OBSTACLES] = obstacles


    

    if sim_wave:
        # use JONSWAP model if available, otherwise fall back to monochromatic wave
        if JONSWAP is not None:
            # read waves config from sim params (simulator.initial.waves)
            try:
                waves_cfg = param_dict['simulator']['initial'].get('waves', {})
            except Exception:
                waves_cfg = {}

            wind_speed_cfg = waves_cfg.get('wind_speed', 5.0)
            gamma_cfg = waves_cfg.get('gamma', 3.3)
            num_components_cfg = waves_cfg.get('num_components', 256)
            seed_cfg = waves_cfg.get('seed', None)

            # use wind.direction (already in radians in scenario) for wave direction
            pm = JONSWAP(wind_speed=wind_speed_cfg,
                         wind_dir=wind.direction if hasattr(wind, 'direction') else 0.0,
                         gamma=gamma_cfg,
                         num_components=num_components_cfg,
                         seed=seed_cfg)
            environment[WAVE] = pm

            # quick visualization: snapshot of surface at t=0
            def plot_wave_snapshot(model, center=(0.0, 0.0), extent=50.0, nx=100, ny=100, t0=0.0):
                xs = np.linspace(center[0] - extent/2, center[0] + extent/2, nx)
                ys = np.linspace(center[1] - extent/2, center[1] + extent/2, ny)
                X, Y = np.meshgrid(xs, ys)
                Z = np.zeros_like(X)
                for i in range(nx):
                    for j in range(ny):
                        Z[j, i], _, _ = model.surface(X[j, i], Y[j, i], t0)
                fig, ax = plt.subplots(figsize=(6,5))
                pcm = ax.pcolormesh(X, Y, Z, shading='auto', cmap='viridis')
                ax.set_title('Wave surface snapshot (t=0)')
                ax.set_xlabel('x (m)')
                ax.set_ylabel('y (m)')
                fig.colorbar(pcm, ax=ax, label='eta (m)')
                plt.tight_layout()
                if save:
                    fig.savefig('figs/wave_snapshot.png', dpi=150)
                else:
                    plt.show(block=False)

            # call visualization with moderate resolution (non-blocking)
            
        else:
            environment[WAVE] = Wave(length=1., amplitude=.05, direction=0)
        append = "_wave"
    else:
        append = ""
    environment[TRUE_WIND] = wind
    
    # simulation params
    t_end = 1100.0
    print("Wind:Direction", wind.direction)
    #t_end = 57.
    sampletime = .1
    sail_sampletime = 0.5
    N_steps = int(t_end / sampletime)
    # initial values
    x0 = zeros(n_states)
    x0[VEL_X] = 0.
    ref_head = 0.0
    
    if actor_dynamics:
        x0[SAIL_STATE] = 48*pi/180
    
    x, t, r, sail, ref_heading = init_data_arrays(n_states, N_steps, x0)
    
    if True:
        x2, t2, r2, sail2, ref_heading = init_data_arrays(n_states, N_steps, x0)
    
    
    integrator, controller = init_integrator(x0, sampletime)
    integrator2 = simple_integrator(deq_sparse)
    integrator2.set_initial_value(x0, 0)
    
    controller2 = heading_controller(sampletime)

    controller2.calculate_controller_params(YAW_TIMECONSTANT, Q=diag([1E-1, 100, 25])*0.001, r=ones((1,1))*1000)


    def set_predefined_sail_angle():
        predefined_sail_angle = ones(N_steps + 1)
        predefined_sail_angle[:int(30/sampletime)] = 48*pi/180
        #predefined_sail_angle[:int(10/sampletime)] = -65*pi/180
        predefined_sail_angle[int(30/sampletime):] = 33*pi/180
        predefined_sail_angle[int(30/sampletime):int(50/sampletime)] = 48*pi/180
        predefined_sail_angle[int(48/sampletime):int(55/sampletime)] = 41*pi/180
        
        return predefined_sail_angle
    
    def set_predefined_sail_angle2():
        predefined_sail_angle = ones(N_steps + 1)
        predefined_sail_angle[:int(30/sampletime)] = 48*pi/180
        #predefined_sail_angle[:int(10/sampletime)] = -65*pi/180
        #predefined_sail_angle[int(30/sampletime):] = 33*pi/180
        predefined_sail_angle[int(30/sampletime):int(50/sampletime)] = 48*pi/180
        predefined_sail_angle[int(58/sampletime):] = 41*pi/180
        
        return predefined_sail_angle
    
    sail_angle = set_predefined_sail_angle2()
    

    gust_gen = None
    try:
        gusts_cfg = param_dict['simulator']['initial'].get('gusts', {})
    except Exception:
        gusts_cfg = {}
    if GustGenerator is not None and gusts_cfg.get('enabled', False):
        gust_gen = GustGenerator(tau=gusts_cfg.get('tau', 5.0), sigma=gusts_cfg.get('sigma', 1.0), seed=gusts_cfg.get('seed', None))

    reset_interval = gusts_cfg.get('reset_interval', 20.0) if isinstance(gusts_cfg, dict) else 20.0
    x, t, separation, keel, sail_force, sail, r , obstacle_pos= simulate(
        N_steps, x, t, r, sail, environment, controller2, 
        integrator, sampletime, sail_sampletime, global_traj, wind, sail_angle, 
        gust_gen, reset_interval, sim_obstacles, mpc_tracker, ref_heading,
        path_planner=path_planner, planner_update_interval=planner_update_interval
    )
    #x2, t2, separation2, keel2, sail_force2, sail2, r2 , obstacle_pos2= simulate(N_steps, x2, t2, r2, sail, environment, controller2, 
    #                                                       integrator2, sampletime, sail_sampletime, global_traj, wind, sail_angle, None, None, False,mpc_tracker)

    with open('Inputs.csv', 'w', newline='') as csvfile:
    # Create a writer object
        writer = csv.writer(csvfile)
        writer.writerow(['Time', 'X Position', 'Y Position', 'Heading', 'Rudder Angle', 'Sail Angle'])
        for i in range(N_steps + 1):
            writer.writerow([t[i], x[POS_X, i], x[POS_Y, i], x[YAW, i], r[i], sail[i]])


    plots_maneuvers(t, x, r, sail, ref_heading, save, sail_force=sail_force, keel_force=keel, separation=separation, wind=wind, append=append,obstacle_positions = obstacle_pos,global_trajectory=global_traj, water_current=environment[WATER_CURRENT])


    
    

def plots_maneuvers(t, x, r, sail, ref_heading, save, sail_force=None, keel_force=None, separation=None, wind=None, append="",obstacle_positions= None,global_trajectory=None, water_current=None):
    # plots
    if save:
        os.makedirs('figs', exist_ok=True)    
    speeds = [x[VEL_X, :], x[VEL_Y, :], x[VEL_Z, :]]
    speed_axlabels = ['Time / s', 'Speed / m/s']
    speed_labels = ['Forward', 'Leeway', 'Vertical']
    
    fig_speed, tmp = plot_time_fig(time=t, data=speeds, labels=speed_labels, ax_labels=speed_axlabels)
    
    angles = [x[ROLL, :], x[PITCH, :]]#, x[YAW, :]]
    angles_labels = ['Roll', 'Pitch']#, 'Heading']
    axlabels = ['Time / s', 'Angles / degree']
    scale = 180/pi
    
    fig_ang, tmp = plot_time_fig(time=t, data=angles, labels=angles_labels, ax_labels=axlabels, scale=scale)
    
    
    # Plot actual path (red solid) and reference trajectory (blue dashed)
    fig_traj, ax_traj = plot_series(x[POS_X, :], x[POS_Y, :], xlabel='$x_g$ / m', ylabel='$y_g$ / m', label='Actual Path', legend=False)
    actual_path_line = ax_traj.lines[-1]  # last line is actual path
    plot_arrows(x[POS_X, :], x[POS_Y, :], x[YAW, :], fig=fig_traj, ax=ax_traj, color='red')
    start_marker, = ax_traj.plot(x[POS_X, 0], x[POS_Y, 0], marker='x', color='b', markersize=10, linestyle='None', label='Start')

    # Reference trajectory (global, blue dashed)
    x_traj = np.zeros(len(global_trajectory))
    y_traj = np.zeros(len(global_trajectory))
    for i in range(len(global_trajectory)):
        x_traj[i] = global_trajectory[i][0]
        y_traj[i] = global_trajectory[i][1]
    ref_traj_line, = ax_traj.plot(x_traj, y_traj, color='blue', linestyle='--', lw=2, label='Reference Trajectory')

    # Wind arrow (green)
    dx = wind.strength * np.cos(wind.direction)
    dy = wind.strength * np.sin(wind.direction)
    mag = float(np.hypot(dx, dy))
    head_length = 4 * mag if 0.2 * mag > 0.8 else 0.8
    head_width = 2 * mag if 0.05 * mag > 0.4 else 0.4
    wind_arrow = ax_traj.arrow(0,50, 10*dx, 10*dy, width = 2, head_width=head_width, head_length=head_length, length_includes_head=True, fc='green', ec='green')

    # Current arrow (cyan)
    current_handle = None
    if water_current is not None and water_current.speed > 0:
        current_dir_rad = water_current.direction
        current_dx = 5 * np.cos(current_dir_rad)
        current_dy = 5 * np.sin(current_dir_rad)
        ax_traj.arrow(0, 20, 10*current_dx, 10*current_dy, width = 2, head_width=15, head_length=10, length_includes_head=True, fc='cyan', ec='cyan')
        current_handle = Line2D([0], [0], color='cyan', lw=2, label='Current')

    # Legend handles: use actual plot lines for color consistency
    legend_handles = [actual_path_line, ref_traj_line]
    legend_labels = ['Actual Path', 'Reference Trajectory']
    legend_handles.append(Line2D([0], [0], color='green', lw=2, label='Wind'))
    legend_labels.append('Wind')
    if current_handle:
        legend_handles.append(current_handle)
        legend_labels.append('Current')
    legend_handles.append(start_marker)
    legend_labels.append('Start')

    ax_traj.legend(legend_handles, legend_labels)
    x_traj = np.zeros(len(global_trajectory))
    y_traj = np.zeros(len(global_trajectory))
    for i in range(len(global_trajectory)):
        x_traj[i] = global_trajectory[i][0]
        y_traj[i] = global_trajectory[i][1]

        
    #print(x_traj, y_traj)
    ax_traj.plot(x_traj, y_traj, 'g--', label='Global Trajectory')
    color = None
    if obstacle_positions is not None:
        # try to get obstacle objects for colors/labels from the environment
        obs_list = None
        try:
            obs_list = environment[OBSTACLES] if OBSTACLES < len(environment) else None
        except Exception:
            obs_list = None
        plot_obstacles = False
        if plot_obstacles:

            for j in range(obstacle_positions.shape[0]):
                xs = obstacle_positions[j, 0, :]
                ys = obstacle_positions[j, 1, :]

                
                label = f'obs {j}'
                if obs_list is not None and j < len(obs_list):
                    try:
                        c = obs_list[j].get_color()
                        color = tuple([v/255. for v in c])  # normalize
                        # use obstacle type or fallback label
                        label = getattr(obs_list[j], 'type', label)
                    except Exception:
                        color = None

                # plot only points (no connecting line) and mark final position
                ax_traj.scatter(xs, ys, s=1, color=color, label=label)
                ax_traj.scatter(xs[-1], ys[-1], marker='o', color=color)

            # show legend for obstacles
            try:
                ax_traj.legend()
            except Exception:
                pass

    # heading plot
    heading_data = [x[YAW, :] + 2*pi, ref_heading, arctan2(x[VEL_Y, :], x[VEL_X, :])]
    heading_labels = ['Heading', 'Reference', 'Drift']
    fig_heading, ax_heading = plot_time_fig(time=t, data=heading_data, labels=heading_labels, ax_labels=axlabels, scale=scale, ticks='ang')
    
    # Calculate trajectory tracking error (distance from reference trajectory)
    tracking_error = np.zeros(len(t))
    for i in range(len(t)):
        # Find closest point on reference trajectory
        distances = np.sqrt((x_traj - x[POS_X, i])**2 + (y_traj - x[POS_Y, i])**2)
        tracking_error[i] = np.min(distances)
    
    # Trajectory tracking error plot
    fig_error, ax_error = plot_series(t, tracking_error, xlabel='Time / s', ylabel='Tracking Error / m', label='Distance from Reference')
    ax_error.legend()
    
    # Rudder command plot
    rudder_deg = r * 180 / pi
    fig_rudder, ax_rudder = plot_series(t, rudder_deg, xlabel='Time / s', ylabel='Rudder Angle / degree', label='Rudder Command')
    ax_rudder.legend()
    
    # Sail command plot
    sail_deg = sail * 180 / pi
    fig_sail, ax_sail = plot_series(t, sail_deg, xlabel='Time / s', ylabel='Sail Angle / degree', label='Sail Command')
    ax_sail.legend()
    
    if save: 
        fig_heading.savefig('figs/heading'+append+'.eps')
        fig_ang.savefig('figs/angles'+append+'.eps')
        fig_speed.savefig('figs/speeds'+append+'.eps')
        fig_traj.savefig('figs/trajectories'+append+'.eps')
        fig_error.savefig('figs/tracking_error'+append+'.eps')
        fig_rudder.savefig('figs/rudder_command'+append+'.eps')
        fig_sail.savefig('figs/sail_command'+append+'.eps')
        
    

def plot_time_fig(time, data, labels, ax_labels, scale=1., ticks=None):
    fig, ax = None, None
    for i, data_i in enumerate(data):
        fig, ax = plot_series(time, data_i*scale, label=labels[i], xlabel=ax_labels[0], ylabel=ax_labels[1], fig=fig, ax=ax, legend=True)
        
    if ticks is not None:
        if ticks == 'ang':
            ax.set_yticks(np.arange(9)*45)
    return fig, ax


        
        
def scenario_0(save=False):
    n_states = 12
    if actor_dynamics:
        n_states = 14
    ## environment
    wind = TrueWind(0, 6, 6, pi/2) 
    #wind = TrueWind(0, 0, 0, pi/2) 
    environment[SAIL_ANGLE] = 0. /180 * pi
    environment[RUDDER_ANGLE] = 0
    #environment[WAVE] = Wave(50, 0, 1)
    environment[WAVE] = Wave(50, 0, 0)
    environment[TRUE_WIND] = wind
    
    # simulation params
    t_end = 3.
    #t_end = 57.
    sampletime = .01
    sail_sampletime = 5.
    N_steps = int(t_end / sampletime)
    # initial values
    x0 = zeros(n_states)
    x0[VEL_X] = 0.
    if actor_dynamics:
        x0[SAIL_STATE] = 48*pi/180
    
    x, t, r, sail, ref_heading = init_data_arrays(n_states, N_steps, x0)
    integrator, controller = init_integrator(x0, sampletime)
    sail_angle = np.ones(N_steps) * 48*pi/180 # set_predefined_sail_angle()
    
    x, t, separation, keel, sail_force, sail, r , obstacle_pos= simulate(N_steps, x, t, r, sail, environment, 
                                                           controller, integrator, sampletime, sail_sampletime, global_traj, wind, sail_angle, False)
    
    
    fig, tmp = plot_leeways(t, separation, x[VEL_X], x[VEL_Y])
    if save:
        fig.savefig('figs/leeways.eps')

    
def plot_leeways(t, separation, vx, vy):
    ax, fig = None, None
    fig, ax = plot_series(t, vx, xlabel='Time /s', label='Forward speed in $m/s$', ax=ax, fig=fig)
    fig, ax = plot_series(t, vy, xlabel='Time /s', label='Leeway in $m/s$', ax=ax, fig=fig)
    fig, ax = plot_series(t, separation, xlabel='Time /s', label='Flow separation factor', ax=ax, fig=fig)
    
    #ax.grid(True)
    ax.legend()
    ax.set_xlim([0, 3])
    ax.set_ylim([0, 1])
    return fig, ax
    
def simulate(N_steps, x, t, r, sail, environment, controller, integrator, sampletime, sail_sampletime, trajectory, wind=None, predefined_sail_angle=None, gust_gen=None, reset_interval=None, sim_obstacles=False, mpc_tracker=None, ref_heading_arr=None, path_planner=None, planner_update_interval=1.0):
    t1 = perf_counter()
    last_reset_time = 0.0
    last_planner_update_time = 0.0
    local_waypoints = None

    # Prepare obstacle tracking once before the main loop (allocate arrays, record initial positions)
    obstacle_positions = None
    obs_list = None
    # reference heading used by MPC (fallback initial value)
    ref_head = 0.0
    # command smoothing (low-pass) to reduce oscillations
    last_applied_rudder = environment[RUDDER_ANGLE]
    last_applied_sail = environment[SAIL_ANGLE]
    cmd_smooth_alpha = 0.1  # lower -> heavier smoothing
    if sim_obstacles:
        try:
            obs_list = environment[OBSTACLES] if OBSTACLES < len(environment) else None
            if obs_list is None:
                raise Exception('no obstacles in environment')
            n_obs = len(obs_list)
            # shape: (n_obs, 2, N_steps+1)
            obstacle_positions = zeros((n_obs, 2, N_steps+1))
            for j, obs in enumerate(obs_list):
                try:
                    pos = obs.get_pos()
                    obstacle_positions[j, 0, 0] = pos[0]
                    obstacle_positions[j, 1, 0] = pos[1]
                except Exception:
                    obstacle_positions[j, :, 0] = nan
        except Exception:
            obs_list = None
            obstacle_positions = None

    for i in range(N_steps):
        # prepare defaults for gusts
        gx = 0.0
        gy = 0.0

        # current simulation time (use integrator.t when available)
        current_time = integrator.t if hasattr(integrator, 't') else (t[i] if i < t.shape[0] else i * sampletime)

        # apply gusts to true wind if a gust generator is provided
        if gust_gen is not None:
            # periodic reset of gust generator
            current_time = integrator.t if hasattr(integrator, 't') else t[i] if i < t.shape[0] else i*sampletime
            if reset_interval is not None and reset_interval > 0 and (current_time - last_reset_time) >= reset_interval:
                try:
                    gx, gy = gust_gen.step(sampletime)
                    # original wind vector in global coords (wind.x, wind.y)
                    try:
                        base_x = wind.x
                        base_y = wind.y
                        # add gusts
                        wx = base_x + gx
                        wy = base_y + gy
                        strength = sqrt(wx**2 + wy**2)
                        direction = atan2(wy, wx)
                        environment[TRUE_WIND] = TrueWind(wx, wy, strength, direction)
                    except Exception:
                        # if wind unknown, ignore
                        pass
                    gust_gen.reset()
                except Exception:
                    pass

            # original wind vector in global coords (wind.x, wind.y)
            try:
                base_x = wind.x
                base_y = wind.y
                # add gusts
                wx = base_x + gx
                wy = base_y + gy
                strength = sqrt(wx**2 + wy**2)
                direction = atan2(wy, wx)
                environment[TRUE_WIND] = TrueWind(wx, wy, strength, direction)
            except Exception:
                # if wind unknown, ignore
                pass

        # rudder_angle calculation
        speed = sqrt(x[VEL_X, i]**2 + x[VEL_Y, i]**2) 
        drift = arctan2(x[VEL_Y, i], x[VEL_X, i])
        # Use Python's built-in max (not numpy.max which was imported via `from numpy import *`)
        lookahead_dist = builtins.max(20.0, float(speed) * 5.0)
        # Ensure trajectory is a numpy array (generate_global_trajectory returns a list)
        if not isinstance(trajectory, np.ndarray):
            trajectory = np.array(trajectory)
        # current boat position
        pos = np.array([x[POS_X, i], x[POS_Y, i]])
        # global_path: Nx2 or Nx3 array of waypoints
        dists = np.linalg.norm(trajectory[:, :2] - pos[:2], axis=1)
        candidates = np.where(dists > lookahead_dist)[0]
        if len(candidates) == 0:
            idx = -1  # Use last waypoint if none farther than lookahead
        else:
            idx = candidates[0]
        global_Ref_local = trajectory[idx]
        ##ref_heading = mpc_solver(pos_x, pos_y, yaw, vel_x, vel_y, roll, pitch, vel_z, roll_rate, pitch_rate, yaw_rate,
        ##look_ahead_point, environment: dict, current_sail_angle, current_rudder_angle, prev_heading_reference,cur_time ):
        ##  

        # nearest_waypoint expects a sequence of hashable waypoints for the `visited` set check
        waypoints_tuples = [ (float(pt[0]), float(pt[1])) for pt in trajectory[:, :2] ]
        idx, wp = nearest_waypoint( [x[POS_X, i], x[POS_Y, i]], waypoints_tuples, visited)

        dist = math.sqrt( (wp[0]-x[POS_X, i])**2 + (wp[1]-x[POS_Y, i])**2 )
                  
        if dist < 10:
            next_wp = (int(idx) + 1) % len_wp
        else:
            next_wp = idx
        #next_wp = (int(i)) % len_wp
        #print('next wp', idx, wp, dist)
        dx = float(trajectory[next_wp][0]) - float(x[POS_X, i])
        dy = float(trajectory[next_wp][1]) - float(x[POS_Y, i])
        ref_head_glob = math.atan2(dy, dx)
        # record scalar reference heading for plotting / analysis
        if ref_heading_arr is not None:
            try:
                ref_heading_arr[i] = ref_head_glob
            except Exception:
                pass

        # Optionally run the older Opti-based MPC (kept for legacy/diagnostics)
        # Disabled by default to avoid noisy IPOPT failures — set to True above to enable
        if False:
            mpc_opti_solver = mpc_path_planner.mpc_solver(
                    x[POS_X, i], x[POS_Y, i], x[YAW,i], x[VEL_X, i], x[VEL_Y, i], x[ROLL, i], x[PITCH, i],x[VEL_Z, i], x[ROLL_RATE, i], x[PITCH_RATE, i], x[YAW_RATE, i],
                    global_Ref_local, environment, ref_head, current_time)
            try:
                sol = mpc_opti_solver.solve()
                # 4. Extract results
                X_opt = sol.value(mpc_opti_solver.vars["X"])
                U_opt = sol.value(mpc_opti_solver.vars["U"])
                ref_head = U_opt[0, 0]  # first control input as reference heading
                print("\n✅ MPC Solution Found! (old Opti MPC)")
            except RuntimeError as e:
                ref_head = ref_head_glob
                print("\n❌ MPC Solver Failed (old Opti MPC):", e)

        PI_controller = controller.control(ref_head_glob, x[YAW, i], x[YAW_RATE, i], speed, x[ROLL, i], drift_angle=drift)

        rudder_cmd = environment[RUDDER_ANGLE]
        sail_cmd = environment[SAIL_ANGLE]
        
        # Periodic path planner update (nonlinear MPC generates new waypoints)
        if path_planner is not None and (current_time - last_planner_update_time) >= planner_update_interval:
            try:
                current_state = x[:, i]
                waypoints, success = path_planner.solve(current_state, global_traj, next_wp, environment)
                if success and waypoints is not None:
                    local_waypoints = waypoints
                    last_planner_update_time = current_time
            except Exception as e:
                pass  # Silently fall back to global trajectory
        
        # Use local waypoints from path planner if available, otherwise fall back to global trajectory
        traj_np = local_waypoints if local_waypoints is not None else (np.array(global_traj) if not isinstance(global_traj, np.ndarray) else global_traj)
        
        #print("Rudder Control - MPC", rudder_cmd, " Heading Control - PI", PI_controller)
        # use the (possibly gust-perturbed) true wind from the environment
        current_wind = environment[TRUE_WIND] if environment[TRUE_WIND] is not None else wind
        apparent_wind = calculate_apparent_wind(x[YAW, i], x[VEL_X, i], x[VEL_Y, i], current_wind, x[ROLL, i])
        # Call MPC tracker (if provided) to compute optimal rudder/sail commands
        mpc_yaw = None  # Initialize to avoid UnboundLocalError
        if mpc_tracker is not None:
            try:
                rudder_cmd_mpc, sail_cmd_mpc, ok, mpc_yaw = mpc_tracker.solve(
                    traj_np, next_wp, environment, current_time, True, x[:, i])
                if ok:
                    rudder_cmd = rudder_cmd_mpc
                    sail_cmd = sail_cmd_mpc
            except Exception as e:
                # fallback to previous behavior on error
                pass
        

        if i % int(sail_sampletime / sampletime) == 0:
            direct_sail = sail_angle(apparent_wind.angle, apparent_wind.speed, SAIL_STRETCHING)
            #print(" Sail Command:", sail_cmd*180/pi, " Sail Angle Direct:", direct_sail*180/pi)
        else:
            direct_sail = environment[SAIL_ANGLE]
            direct_sail = sail_angle(apparent_wind.angle, apparent_wind.speed, SAIL_STRETCHING)
            rudder_cmd = environment[RUDDER_ANGLE]
            sail_cmd = environment[SAIL_ANGLE]
        ##sail_opt = sail_angle_optimal(apparent_wind.angle, x[VEL_X, i], x[VEL_Y, i], x[ROLL, i])
        integrator.integrate(integrator.t+sampletime)
        t[i+1] = integrator.t
        x[:, i+1] = integrator.y
        
        # Apply smoothing to commands before writing into environment
        # Use predefined sail angle if provided, otherwise use smoothed MPC/direct command
        applied_rudder = cmd_smooth_alpha * last_applied_rudder + (1.0 - cmd_smooth_alpha) * float(rudder_cmd)
        if predefined_sail_angle is not None:
            applied_sail = float(predefined_sail_angle[i])
        else:
            applied_sail = cmd_smooth_alpha * last_applied_sail + (1.0 - cmd_smooth_alpha) * float(sail_cmd)

        # write into environment and history
        environment[RUDDER_ANGLE] = applied_rudder
        environment[SAIL_ANGLE] = applied_sail
        last_applied_rudder = applied_rudder
        last_applied_sail = applied_sail
        r[i] = environment[RUDDER_ANGLE]
        sail[i] = environment[SAIL_ANGLE]
        # advance obstacles by sampletime and record their new positions (if any)
        if obs_list is not None and obstacle_positions is not None:
            for j, obs in enumerate(obs_list):
                if j < 4:
                    obs.update_pos(sampletime)
                    pos = obs.get_pos()
                    obstacle_positions[j, 0, i+1] = pos[0]
                    obstacle_positions[j, 1, i+1] = pos[1]
                else:
                    vel = int(t[i+1]/2000)
                    vel = vel%2
                    rad = j*5*(t[i+1]/500)
                    if vel ==0:
                        vel = -1
                    else:
                        vel = 1
                    if t[i+1] > 5000:
                        rad = rad*10

                    obs.update_circular_pos(rad, j*0.005*vel, t[i+1])
                    pos = obs.get_pos()
                    obstacle_positions[j, 0, i+1] = pos[0]
                    obstacle_positions[j, 1, i+1] = pos[1]
                if t[i+1]%150 ==0:
                    pos = obs.get_pos()
                    obs.random_reset( (pos[0] - 15,pos[0] + 15),(pos[1] - 10,pos[1] + 10), 10)
    #'computation time', perf_counter()-t1)
    # forces (post-processing). Use GPU backend arrays when available.
    sail_force = xp.zeros((2, x.shape[1]))
    keel = xp.zeros((2, x.shape[1]))
    separation = xp.zeros((x.shape[1],))
    for i in range(x.shape[1]):
        # use the gust-modified wind for force calculations
        current_wind = environment[TRUE_WIND] if environment[TRUE_WIND] is not None else wind
        apparent_wind = calculate_apparent_wind(x[YAW, i], x[VEL_X, i], x[VEL_Y, i], current_wind, x[ROLL, i])
        force = calculate_sail_force(x[ROLL, i], apparent_wind, np.sign(apparent_wind.angle)*sail[i])
        # write into device arrays (or numpy arrays if cupy unavailable)
        sail_force[0, i] = force.x
        sail_force[1, i] = force.y
        speed = np.sqrt(x[VEL_X, i]**2+ x[VEL_Y, i]**2)
        lateral_force, lateral_separation     = calculate_lateral_force(x[VEL_X, i], x[VEL_Y, i], x[YAW, i], speed)
        keel[0, i] = lateral_force.x
        keel[1, i] = lateral_force.y
        separation[i] = lateral_separation

    # Convert device arrays back to NumPy for downstream code that expects CPU arrays
    if HAS_CUPY:
        try:
            sail_force = to_cpu(sail_force)
            keel = to_cpu(keel)
            separation = to_cpu(separation)
        except Exception:
            pass
        
    return x, t, separation, keel, sail_force, sail, r, obstacle_positions

class simple_integrator(object):
    def __init__(self, deq):
        self.t = 0
        self.deq = deq
        self.max_sample_time = .01

    def set_initial_value(self, x0, t0):
        self.y = x0
        self.t = t0

    def integrate(self, end_time):
        while end_time - self.t > 1.1 * self.max_sample_time:
            self.integrate(self.t + self.max_sample_time)
        self.y += self.deq(self.t, self.y) * (end_time - self.t)
        self.t = end_time
    
    def set_initial_value(self, x0, t0):
        
        self.y = x0
        self.t = t0
        
    def integrate(self, end_time):
        while end_time - self.t > 1.1 * self.max_sample_time:
            self.integrate(self.t + self.max_sample_time)
            
        
        
        self.y += self.deq(self.t, self.y) * (end_time - self.t)
        self.t = end_time
    
def plot_arrows(x, y, directions, fig=None, ax=None, color=None):
    if fig is None:
        fig = plt.figure()
    if ax is None:
        # default to a single axes if none provided
        ax = fig.add_subplot(1, 1, 1)
    if color is None:
        color = 'k'
    
    length = mean(abs(x[1:]-x[:-1]))
    #length = .2
    
    for i in range(x.shape[0]):
        ax.arrow(x[i], y[i], length*cos(directions[i]), length*sin(directions[i]), head_width=.05, head_length=.1, fc=color, ec=color)
    

    
def plot_series(x, y, fig=None, ax=None, N_subplot=1, n_subplot=1, title=None, xlabel=None, ylabel=None, label=None, legend=False):
    if fig is None:
        fig = plt.figure()
    if ax is None:
        ax = fig.add_subplot(N_subplot, 1, n_subplot)
    ax.plot(x, y, label=label)
    if not xlabel is None:
        ax.set_xlabel(xlabel)
    if not ylabel is None:
        ax.set_ylabel(ylabel)
    ax.grid(True)
    
    if legend:
        ax.legend()
    return fig, ax
    
if __name__ == "__main__":
    main()
