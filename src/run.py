
from heading_controller import heading_controller
from generate_global_traj import generate_global_trajectory
from simulation import *
from obstacles import Obstacle_Object
try:
    from waves import JONSWAP
except Exception:
    JONSWAP = None
try:
    from gusts import GustGenerator
except Exception:
    GustGenerator = None
from numpy import *
import matplotlib.pyplot as plt
from sail_angle import sail_angle
from time import perf_counter
from trajectory import*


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
    controller = heading_controller(sampletime, max_rudder_angle=15*pi/180)
    controller.calculate_controller_params(YAW_TIMECONSTANT)
    
    return integrator, controller

def scenario_1(save=False):
    n_states = 12
    if actor_dynamics:
        n_states = 14
    #def set_environment():
    ## environment
    #wind = TrueWind(0, 3, 3, pi/2)
    wind = TrueWind(0, 5, 5, pi/2)
    #wind = TrueWind(0, 2, 2, pi/2) 
    #wind = TrueWind(0, 0, 0, pi/2) 
    environment[SAIL_ANGLE] = 0. /180 * pi
    environment[RUDDER_ANGLE] = 0
    environment[WAVE] = Wave(0.01, 0, 0)
    sim_wave = True
    sim_obstacles = True

    if sim_obstacles:
        obs1 = Obstacle_Object(init_pos=(20.0, 20.0), init_vel=(0.1, 0.5), radius=5.0, type="circle", color=(255,0,0), acc=(0.0,0.0))
        obs2 = Obstacle_Object(init_pos=(60.0, -10.0), init_vel=(0.5, 1.0), radius=7.0, type="circle", color=(0,255,0), acc=(0.0,0.0))
        obs3 = Obstacle_Object(init_pos=(10.0, 30.0), init_vel=(0.0, 0.0), radius=6.0, type="circle", color=(0,0,255), acc=(0.0,0.0))
        obstacles = [obs1, obs2, obs3]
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
            try:
                plot_wave_snapshot(pm, center=(0,0), extent=50.0, nx=100, ny=100, t0=0.0)
            except Exception as e:
                print(f"Wave snapshot plotting failed: {e}")
        else:
            environment[WAVE] = Wave(length=1., amplitude=.05, direction=0)
        append = "_wave"
    else:
        append = ""
    environment[TRUE_WIND] = wind
    
    # simulation params
    t_end = 1000
    #t_end = 57.
    sampletime = .1
    sail_sampletime = 2.
    N_steps = int(t_end / sampletime)
    # initial values
    x0 = zeros(n_states)
    x0[VEL_X] = 0.
    
    if actor_dynamics:
        x0[SAIL_STATE] = 48*pi/180
    
    x, t, r, sail, ref_heading = init_data_arrays(n_states, N_steps, x0)
    
    if True:
        x2, t2, r2, sail2, ref_heading = init_data_arrays(n_states, N_steps, x0)
    
    
    integrator, controller = init_integrator(x0, sampletime)
    integrator2 = simple_integrator(deq_sparse)
    integrator2.set_initial_value(x0, 0)
    
    controller2 = heading_controller(sampletime)

    controller2.calculate_controller_params(YAW_TIMECONSTANT, Q=diag([1E-1, 1, 5]), r=ones((1,1))*1000)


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
    x, t, separation, keel, sail_force, sail, r = simulate(N_steps, x, t, r, sail, environment, controller, 
                                                            integrator, sampletime, sail_sampletime, global_traj, wind, sail_angle, gust_gen, reset_interval, sim_obstacles)
    x2, t2, separation2, keel2, sail_force2, sail2, r2 = simulate(N_steps, x2, t2, r2, sail, environment, controller, 
                                                            integrator2, sampletime, sail_sampletime, global_traj, wind, sail_angle, None, None, False)
    
    
    plots_manoevers(t, x, r, sail, ref_heading, save, sail_force=sail_force, keel_force=keel, separation=separation, wind=wind, append=append)


    
    

def plots_manoevers(t, x, r, sail, ref_heading, save, sail_force=None, keel_force=None, separation=None, wind=None, append=""):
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
    
    
    fig_traj, ax_traj = plot_series(x[POS_X, :], x[POS_Y, :], xlabel='$x_g$ / m', ylabel='$y_g$ / m')
    plot_arrows(x[POS_X, :], x[POS_Y, :], x[YAW, :], fig=fig_traj, ax=ax_traj, color='red')
    ax_traj.plot(x[POS_X, 0], x[POS_Y, 0], 'xb', markersize=10)
    ax_traj.arrow(0, -25, wind.x, wind.y, head_width=1.5, head_length=3, width=.5, fc='green', ec='green')
    
    #ax_traj.legend(['route', 'start', 'wind'])
    
    # heading plot
    heading_data = [x[YAW, :] + 2*pi, ref_heading, arctan2(x[VEL_Y, :], x[VEL_X, :])]
    heading_labels = ['Heading', 'Reference', 'Drift']
    fig_heading, ax_heading = plot_time_fig(time=t, data=heading_data, labels=heading_labels, ax_labels=axlabels, scale=scale, ticks='ang')
    
    
    if save: 
        fig_heading.savefig('figs/heading'+append+'.eps')
        fig_ang.savefig('figs/angles'+append+'.eps')
        fig_speed.savefig('figs/speeds'+append+'.eps')
        fig_traj.savefig('figs/trajectories'+append+'.eps')
        
    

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
    
    x, t, separation, keel, sail_force, sail, r = simulate(N_steps, x, t, r, sail, environment, 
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
    
def simulate(N_steps, x, t, r, sail, environment, controller, integrator, sampletime, sail_sampletime, trajectory, wind=None, predefined_sail_angle=None, gust_gen=None, reset_interval=None, sim_obstacles=False):
    t1 = perf_counter()
    last_reset_time = 0.0

            
    for i in range(N_steps):
        # apply gusts to true wind if a gust generator is provided
        if sim_obstacles:
            try:
                obs_list = environment[OBSTACLES]
                n_obs = len(obs_list)
                    # Prepare obstacle tracking if requested
                    obstacle_positions = None
                    obs_list = None
                    if sim_obstacles:
                        try:
                            obs_list = environment[OBSTACLES]
                            n_obs = len(obs_list)
                            # shape: (n_obs, 2, N_steps+1)
                            obstacle_positions = zeros((n_obs, 2, N_steps+1))
                            for j, obs in enumerate(obs_list):
                                pos = obs.get_pos()
                                obstacle_positions[j, 0, 0] = pos[0]
                                obstacle_positions[j, 1, 0] = pos[1]
                        except Exception:
                            obs_list = None
                            obstacle_positions = None
                    pos = obs.get_pos()
                    obstacle_positions[j, 0, 0] = pos[0]
                    obstacle_positions[j, 1, 0] = pos[1]
            except Exception:
                obs_list = None
                obstacle_positions = None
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
                        strength = np.sqrt(wx**2 + wy**2)
                        direction = atan2(wy, wx)
                        environment[TRUE_WIND] = TrueWind(wx, wy, strength, direction)
                    except Exception:
                        # if wind unknown, ignore
                        pass
                    gust_gen.reset()
                except Exception:
                    pass
                    # Prepare obstacle tracking if requested
                    obstacle_positions = None
                    obs_list = None
                    
            # original wind vector in global coords (wind.x, wind.y)
            try:
                base_x = wind.x
                base_y = wind.y
                # add gusts
                wx = base_x + gx
                wy = base_y + gy
                strength = np.sqrt(wx**2 + wy**2)
                direction = atan2(wy, wx)
                environment[TRUE_WIND] = TrueWind(wx, wy, strength, direction)
            except Exception:
                # if wind unknown, ignore
                pass
        
        # rudder_angle calculation
        speed = sqrt(x[VEL_X, i]**2 + x[VEL_Y, i]**2) 
        drift = arctan2(x[VEL_Y, i], x[VEL_X, i])

        
        idx, wp = nearest_waypoint( [x[POS_X, i], x[POS_Y, i]], trajectory,visited)
        #visited.add(wp)

        dist = math.sqrt( (wp[0]-x[POS_X, i])**2 + (wp[1]-x[POS_Y, i])**2 )
        
        if dist < 10:
            next_wp = (int(idx) + 1) % len_wp
        else:
            next_wp = idx
        print('next wp', idx, wp, dist)
        dx = float(trajectory[i][0]) - float(x[POS_X, i])
        dy = float(trajectory[i][1]) - float(x[POS_Y, i])
        ref_head = math.atan2(dy, dx)
        
        environment[RUDDER_ANGLE] = controller.control(ref_head, x[YAW, i], x[YAW_RATE, i], speed, x[ROLL, i], drift_angle=drift)
        #if t[i] < 80:
        r[i] = environment[RUDDER_ANGLE]
        #else:
            #r[i] = controller2.controll(ref_heading[i], x[YAW, i], x[YAW_RATE, i], speed, x[ROLL, i])#-.3 /180 *pi
            #environment[RUDDER_ANGLE] = r[i]
            
        if not predefined_sail_angle is None:
            sail[i] = predefined_sail_angle[i]
            environment[SAIL_ANGLE] = sail[i]
        else:
            if not i%int(sail_sampletime/sampletime):
                # use the (possibly gust-perturbed) true wind from the environment
                current_wind = environment[TRUE_WIND] if environment[TRUE_WIND] is not None else wind
                apparent_wind = calculate_apparent_wind(x[YAW, i], x[VEL_X, i], x[VEL_Y, i], current_wind, x[ROLL, i])        
                environment[SAIL_ANGLE] = sail_angle(apparent_wind.angle, apparent_wind.speed, SAIL_STRETCHING)
                
                #print apparent_wind.angle/pi*180, wind.direction/pi*180, x[VEL_X, i], x[VEL_Y, i], wind.strength, apparent_wind.speed, x[YAW, i]/pi*180
                
                sail[i] = environment[SAIL_ANGLE]    
                
            else:
                sail[i] = sail[i-1]
            
    

        integrator.integrate(integrator.t+sampletime)
        t[i+1] = integrator.t
        x[:, i+1] = integrator.y
        #print 'time', t[i]
    print('computation time', perf_counter()-t1)
    # forces
    sail_force = np.zeros((2, x.shape[1]))
    keel = np.zeros((2, x.shape[1]))
    separation = np.zeros((x.shape[1]))
    for i in range(x.shape[1]):
        # use the gust-modified wind for force calculations
        current_wind = environment[TRUE_WIND] if environment[TRUE_WIND] is not None else wind
        apparent_wind = calculate_apparent_wind(x[YAW, i], x[VEL_X, i], x[VEL_Y, i], current_wind, x[ROLL, i])
        force = calculate_sail_force(x[ROLL, i], apparent_wind, np.sign(apparent_wind.angle)*sail[i])
        sail_force[:, i] = [force.x, force.y]
        speed = np.sqrt(x[VEL_X, i]**2+ x[VEL_Y, i]**2)
        lateral_force, lateral_separation     = calculate_lateral_force(x[VEL_X, i], x[VEL_Y, i], x[YAW, i], speed)
        keel[:, i] = [lateral_force.x, lateral_force.y]
        
        separation[i] = lateral_separation
        
    return x, t, separation, keel, sail_force, sail, r

class simple_integrator(object):
    
    def __init__(self, deq):
        
        self.t = 0
        self.deq = deq
        self.max_sample_time = .01
        pass
    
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
        ax = fig.add_subplot(N_subplot, 1, n_subplot)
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
