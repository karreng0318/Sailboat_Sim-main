import math

from heading_controller import heading_controller
from smc_yaw_controller import EventTriggeredYawSMC, YawSMC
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
from sail_angle import sail_angle
from time import perf_counter
from trajectory import*
import mpc_linear_from_yaml as mpc_yaml
import csv



deq = solve
len_wp = 5000*2
# Built at import: uses env ``SAILBOAT_PATH_ID`` (default 1) and ``SAILBOAT_TRAJ_POINTS`` (default 10000).
# ``main()`` can override with ``--path-id`` / ``--traj-points`` before ``scenario_1``.
global_traj, _, _ = generate_global_trajectory()
# Legacy: global ``visited`` was used with ``nearest_waypoint``; path following now uses
# polyline projection + lookahead in ``simulate``. Kept for any external imports.
visited = set()


def main():
    import argparse

    global global_traj

    parser = argparse.ArgumentParser(description='Sailboat nonlinear simulation (run.py).')
    parser.add_argument(
        '--path-id',
        type=int,
        default=None,
        metavar='ID',
        help='Trajectory preset (1–4 B-splines, 7–12 open probes). Default: env SAILBOAT_PATH_ID or 1.',
    )
    parser.add_argument(
        '--traj-points',
        type=int,
        default=None,
        metavar='N',
        help='Number of reference waypoints along the path (plot resolution). '
             'Guidance/MPC downsample to 5000 internally. Default: env SAILBOAT_TRAJ_POINTS or 10000.',
    )
    parser.add_argument(
        '--ieee-plots',
        action='store_true',
        help='After simulation, write IEEE-style figures to figs/ieee/ (uses Inputs.csv).',
    )
    parser.add_argument(
        '--heading',
        type=str,
        default='mpc',
        choices=('mpc', 'riccati', 'smc', 'et_smc'),
        help='Rudder law: LinearMPC (default), Riccati, continuous YawSMC, or event-triggered YawSMC.',
    )
    parser.add_argument('--no-show', action='store_true', help='Do not open matplotlib windows.')
    parser.add_argument('--smc-lambda', type=float, default=0.3)
    parser.add_argument('--smc-k', type=float, default=0.20)
    parser.add_argument('--smc-phi', type=float, default=0.30)
    parser.add_argument(
        '--smc-ff-gain',
        type=float,
        default=1.0,
        help='Scale on (ψ̈d−fr)/gr feedforward; 1=full FF+SMC, 0=SMC only.',
    )
    parser.add_argument(
        '--smc-cascade',
        action='store_true',
        help='Cascaded 2nd-order SMC: e_y,e_ψ → r_d → yaw-rate surface.',
    )
    parser.add_argument(
        '--smc-lambda-y',
        type=float,
        default=0.015,
        help='CTE → yaw-rate gain in cascade mode [rad/s per m].',
    )
    parser.add_argument('--et-smc-sigma', type=float, default=0.08)
    parser.add_argument('--et-smc-tmax', type=float, default=0.5)
    parser.add_argument(
        '--smc-lookahead-s',
        type=float,
        default=30.0,
        metavar='T',
        help='Sample the path at s* + max(80, V*T) metres. Ignored if --smc-lookahead-m is set.',
    )
    parser.add_argument(
        '--smc-lookahead-m',
        type=float,
        default=None,
        metavar='L',
        help='Fixed lookahead distance [m] for the SMC path sample (overrides --smc-lookahead-s).',
    )
    args = parser.parse_args()
    if args.path_id is not None or args.traj_points is not None:
        kw = {}
        if args.path_id is not None:
            kw['path_selected'] = args.path_id
        if args.traj_points is not None:
            kw['N'] = args.traj_points
        global_traj, _, _ = generate_global_trajectory(**kw)
        _pid = kw.get('path_selected', 'env')
        print('Regenerated global_traj: path_id=%s, N=%d' % (_pid, len(global_traj)))

    save = True
    # save=False

    scenario_1(
        save=save,
        heading=str(args.heading),
        smc_lambda=float(args.smc_lambda),
        smc_k=float(args.smc_k),
        smc_phi=float(args.smc_phi),
        smc_ff_gain=float(args.smc_ff_gain),
        smc_cascade=bool(args.smc_cascade),
        smc_lambda_y=float(args.smc_lambda_y),
        smc_lookahead_s=float(args.smc_lookahead_s),
        smc_lookahead_m=args.smc_lookahead_m,
        et_smc_sigma=float(args.et_smc_sigma),
        et_smc_tmax=float(args.et_smc_tmax),
    )
    if args.ieee_plots:
        try:
            from plot_ieee_sim import generate_all, load_from_csv
            from pathlib import Path
            import numpy as np
            traj_xy = np.asarray(global_traj, dtype=float)[:, :2]
            csv_p = Path('Inputs.csv')
            if csv_p.exists():
                generate_all(load_from_csv(csv_p, traj_xy), Path('figs/ieee'))
            else:
                print('IEEE plots skipped: Inputs.csv not found')
        except Exception as e:
            print('IEEE plots failed:', e)
    visited = set()
    """scenario_0(save=save)"""
    
    if not args.no_show:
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
    integrator = ode(fun).set_integrator('dopri5', nsteps=10000)
    integrator.set_initial_value(x0, 0)
    # init heading controller
    controller = heading_controller(sampletime, max_rudder_angle=85*pi/180)
    controller.calculate_controller_params(YAW_TIMECONSTANT)
    
    return integrator, controller

def scenario_1(
    save=False,
    heading="mpc",
    smc_lambda=0.3,
    smc_k=0.20,
    smc_phi=0.30,
    smc_ff_gain=1.0,
    smc_cascade=False,
    smc_lambda_y=0.015,
    smc_lookahead_s=30.0,
    smc_lookahead_m=None,
    et_smc_sigma=0.08,
    et_smc_tmax=0.5,
):
    global global_traj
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
    
    # Level 2: Linear MPC (same weights for every path).
    sampletime_mpc = 0.1
    _mpc_ref = os.environ.get("SAILBOAT_MPC_REFERENCE", "waypoint").strip().lower()
    if _mpc_ref not in ("waypoint", "arclength"):
        _mpc_ref = "waypoint"
    mpc_cfg = mpc_yaml.LinearMPCConfig(
        horizon=50, dt=sampletime_mpc, reference_mode=_mpc_ref
    )
    heading_law = str(heading).strip().lower()
    if heading_law in ("smc", "et_smc", "riccati"):
        mpc_tracker = None
    else:
        mpc_tracker = mpc_yaml.LinearMPCFromYAML(mpc_cfg)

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

            # Wave propagation direction from YAML (fixed sea state); NOT tied to wind_direction.
            wave_direction_cfg = param_dict['simulator']['initial'].get('wave_direction', 0.0)
            wave_dir_rad = float(wave_direction_cfg) * pi / 180.0
            pm = JONSWAP(wind_speed=wind_speed_cfg,
                         wind_dir=wave_dir_rad,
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
    t_end = 720
    print("Wind:Direction", wind.direction)
    #t_end = 57.
    sampletime = .1
    sail_sampletime = 0.5
    N_steps = int(t_end / sampletime)
    # initial values — place boat on the reference path (not a fixed origin unrelated to traj[0])
    gt = np.asarray(global_traj, dtype=float)
    x0 = zeros(n_states)
    x0[VEL_X] = 0.
    ref_head = 0.0
    if gt.ndim == 2 and gt.shape[0] >= 2 and gt.shape[1] >= 2:
        x0[POS_X] = float(gt[0, 0])
        x0[POS_Y] = float(gt[0, 1])
        dx = float(gt[1, 0]) - x0[POS_X]
        dy = float(gt[1, 1]) - x0[POS_Y]
        if math.hypot(dx, dy) > 1e-6:
            x0[YAW] = math.atan2(dy, dx)
    # Heading SMC inverts 1/g_r ~ 1/V^2. Start with way-on so it cannot pirouette at rest.
    if heading_law in ("smc", "et_smc"):
        v0 = 2.0
        x0[VEL_X] = v0 * math.cos(float(x0[YAW]))
        x0[VEL_Y] = v0 * math.sin(float(x0[YAW]))
    
    if actor_dynamics:
        x0[SAIL_STATE] = 48*pi/180
    
    x, t, r, sail, ref_heading = init_data_arrays(n_states, N_steps, x0)
    
    if True:
        x2, t2, r2, sail2, ref_heading = init_data_arrays(n_states, N_steps, x0)
    
    
    integrator, controller = init_integrator(x0, sampletime)
    integrator2 = simple_integrator(deq_sparse)
    integrator2.set_initial_value(x0, 0)
    
    if heading_law in ("smc", "et_smc"):
        smc_kw = dict(
            lambda_psi=float(smc_lambda),
            k_psi=float(smc_k),
            phi_psi=float(smc_phi),
            ff_gain=float(smc_ff_gain),
            cascade=bool(smc_cascade),
            lambda_y=float(smc_lambda_y),
            max_rudder_angle=35.0 * pi / 180.0,
            consistent_surface=True,
            min_turn_radius_m=8.0,
        )
        if heading_law == "et_smc":
            controller2 = EventTriggeredYawSMC(
                sampletime,
                sigma=float(et_smc_sigma),
                t_max=float(et_smc_tmax),
                **smc_kw,
            )
            tag = "ET-YawSMC σ=%.3f Tmax=%.2fs" % (et_smc_sigma, et_smc_tmax)
        else:
            controller2 = YawSMC(sampletime, **smc_kw)
            tag = "YawSMC"
        if smc_lookahead_m is not None:
            print(
                "Heading: %s  λ=%.3f  k=%.3f  φ=%.3f  LOS sample L=%.1f m (no MPC)"
                % (tag, smc_lambda, smc_k, smc_phi, float(smc_lookahead_m))
            )
        else:
            print(
                "Heading: %s  λ=%.3f  k=%.3f  φ=%.3f  LOS sample T=%.1f s (no MPC)"
                % (tag, smc_lambda, smc_k, smc_phi, float(smc_lookahead_s))
            )
    else:
        controller2 = heading_controller(sampletime)
        controller2.calculate_controller_params(
            YAW_TIMECONSTANT, Q=diag([1E-1, 100, 25]) * 0.001, r=ones((1, 1)) * 1000
        )
        if heading_law == "riccati":
            print("Heading: Riccati PI (no MPC)")
        else:
            print("Heading: LinearMPC (Riccati PI computed but unused)")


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
    
    # origin/main: predefined sail schedule + MPC rudder/sail (MPC sail overwritten on most steps)
    sail_angle = set_predefined_sail_angle2()
    

    gust_gen = None
    try:
        gusts_cfg = param_dict['simulator']['initial'].get('gusts', {})
    except Exception:
        gusts_cfg = {}
    if GustGenerator is not None and gusts_cfg.get('enabled', False):
        gust_gen = GustGenerator(tau=gusts_cfg.get('tau', 5.0), sigma=gusts_cfg.get('sigma', 1.0), seed=gusts_cfg.get('seed', None))

    reset_interval = gusts_cfg.get('reset_interval', 20.0) if isinstance(gusts_cfg, dict) else 20.0
    ref_points = zeros((N_steps + 1, 2))
    wind_log = zeros((N_steps + 1, 2))
    aw_log = zeros((N_steps + 1, 2))
    x, t, separation, keel, sail_force, sail, r , obstacle_pos= simulate(
        N_steps, x, t, r, sail, environment, controller2, 
        integrator, sampletime, sail_sampletime, global_traj, wind, sail_angle, 
        gust_gen, reset_interval, sim_obstacles, mpc_tracker, ref_heading, ref_points,
        path_planner=path_planner, planner_update_interval=planner_update_interval,
        wind_log_arr=wind_log, apparent_wind_log_arr=aw_log,
        lookahead_time_s=float(smc_lookahead_s) if heading_law in ("smc", "et_smc") else None,
        lookahead_dist_m=float(smc_lookahead_m) if (heading_law in ("smc", "et_smc") and smc_lookahead_m is not None) else None,
        heading_ref="los" if heading_law in ("smc", "et_smc") else "tangent",
    )
    #x2, t2, separation2, keel2, sail_force2, sail2, r2 , obstacle_pos2= simulate(N_steps, x2, t2, r2, sail, environment, controller2, 
    #                                                       integrator2, sampletime, sail_sampletime, global_traj, wind, sail_angle, None, None, False,mpc_tracker)

    with open('Inputs.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            'Time', 'X', 'Y', 'Yaw', 'Vx', 'Vy', 'Vz', 'Roll', 'Pitch', 'YawRate',
            'Rudder', 'Sail', 'RefHeading', 'RefLx', 'RefLy', 'WindSpeed', 'ApparentWindSpeed',
        ])
        for i in range(N_steps + 1):
            writer.writerow([
                t[i], x[POS_X, i], x[POS_Y, i], x[YAW, i],
                x[VEL_X, i], x[VEL_Y, i], x[VEL_Z, i],
                x[ROLL, i], x[PITCH, i], x[YAW_RATE, i],
                r[i], sail[i], ref_heading[i],
                ref_points[i, 0], ref_points[i, 1],
                wind_log[i, 0], aw_log[i, 0],
            ])


    plots_maneuvers(
        t,
        x,
        r,
        sail,
        ref_heading,
        save,
        sail_force=sail_force,
        keel_force=keel,
        separation=separation,
        wind=wind,
        append=append,
        obstacle_positions=obstacle_pos,
        global_trajectory=global_traj,
        water_current=environment[WATER_CURRENT],
        followed_ref_points=ref_points,
        wind_log=wind_log,
        apparent_wind_log=aw_log,
        wave_env=environment[WAVE],
    )


    
    

def _save_fig_ieee(fig, stem: str, append: str = "") -> None:
    """Save figure as IEEE PDF+PNG under figs/ieee/ and legacy EPS under figs/."""
    os.makedirs('figs', exist_ok=True)
    os.makedirs('figs/ieee', exist_ok=True)
    base = stem + append
    fig.savefig('figs/ieee/' + base + '.pdf')
    fig.savefig('figs/ieee/' + base + '.png')
    try:
        fig.savefig('figs/' + base + '.eps')
    except Exception:
        pass


def _cross_track_polyline(traj_xy, px, py, closed: bool) -> float:
    """Perpendicular distance to path polyline (same metric as MPC guidance)."""
    geom = _prepare_polyline_geometry(np.asarray(traj_xy, dtype=float), closed)
    _, si, u = _project_point_on_polyline_geom(geom, float(px), float(py))
    sj = int(geom.sj_idx[si])
    ax, ay = float(geom.traj[si, 0]), float(geom.traj[si, 1])
    bx, by = float(geom.traj[sj, 0]), float(geom.traj[sj, 1])
    qx = ax + float(u) * (bx - ax)
    qy = ay + float(u) * (by - ay)
    return float(math.hypot(float(px) - qx, float(py) - qy))


def _wave_speed_direction(wave) -> tuple[float, float]:
    """Peak phase speed [m/s] and propagation direction [rad] (global x-y frame)."""
    g = 9.81
    if wave is None:
        return 0.0, 0.0
    if hasattr(wave, "omega_p"):
        speed = g / float(wave.omega_p)
        if hasattr(wave, "dirs") and hasattr(wave, "amps"):
            w = np.abs(np.asarray(wave.amps)) ** 2
            dirs = np.asarray(wave.dirs, dtype=float)
            wsum = float(np.sum(w))
            if wsum > 1e-18:
                mx = float(np.sum(w * np.cos(dirs)) / wsum)
                my = float(np.sum(w * np.sin(dirs)) / wsum)
                return speed, math.atan2(my, mx)
        if hasattr(wave, "sample_wave"):
            sw = wave.sample_wave()
            return speed, float(sw["direction"])
        return speed, float(getattr(wave, "wind_dir", 0.0))
    length = float(getattr(wave, "length", 0.0))
    direction = float(getattr(wave, "direction", 0.0))
    if abs(direction) > 2.0 * pi:
        direction = direction * pi / 180.0
    if length > 1e-6:
        speed = math.sqrt(g * length / (2.0 * pi))
    else:
        speed = 0.0
    return speed, direction


def _draw_fixed_direction_arrow(
    ax,
    direction_rad: float,
    anchor_xy: tuple[float, float],
    length_data: float,
    *,
    color: str,
) -> None:
    """Fixed-length arrow in data coordinates (bearing matches plot x-y axes)."""
    import matplotlib.patches as mpatches

    ax_x, ax_y = anchor_xy
    ux = math.cos(direction_rad)
    uy = math.sin(direction_rad)
    patch = mpatches.FancyArrowPatch(
        (ax_x, ax_y),
        (ax_x + length_data * ux, ax_y + length_data * uy),
        arrowstyle="-|>",
        mutation_scale=22,
        linewidth=2.5,
        color=color,
        zorder=15,
        clip_on=False,
    )
    patch.set_transform(ax.transData)
    ax.add_patch(patch)


def plots_maneuvers(
    t,
    x,
    r,
    sail,
    ref_heading,
    save,
    sail_force=None,
    keel_force=None,
    separation=None,
    wind=None,
    append="",
    obstacle_positions=None,
    global_trajectory=None,
    water_current=None,
    followed_ref_points=None,
    wind_log=None,
    apparent_wind_log=None,
    wave_env=None,
):
    if save:
        os.makedirs('figs', exist_ok=True)
        os.makedirs('figs/ieee', exist_ok=True)
        try:
            from ieee_plot_style import apply_ieee_style
            apply_ieee_style()
        except Exception:
            pass
    speeds = [x[VEL_X, :], x[VEL_Y, :], x[VEL_Z, :]]
    speed_axlabels = ['Time / s', 'Speed / m/s']
    speed_labels = ['Forward', 'Leeway', 'Vertical']
    
    fig_speed, tmp = plot_time_fig(time=t, data=speeds, labels=speed_labels, ax_labels=speed_axlabels)
    
    angles = [x[ROLL, :], x[PITCH, :], x[YAW_RATE, :]]
    angles_labels = ['Roll', 'Pitch', 'Yaw rate']
    axlabels = ['Time / s', 'Angles / degree']
    scale = 180/pi
    
    fig_ang, tmp = plot_time_fig(time=t, data=angles, labels=angles_labels, ax_labels=axlabels, scale=scale)
    
    
    # Trajectory: reference path and actual boat path only
    fig_traj, ax_traj = plt.subplots(figsize=(6.0, 5.0))
    traj_xy = np.asarray(global_trajectory, dtype=float)[:, :2]
    ax_traj.plot(
        traj_xy[:, 0],
        traj_xy[:, 1],
        color="blue",
        linestyle="--",
        lw=1.5,
        label="Reference trajectory",
    )
    ax_traj.plot(
        x[POS_X, :],
        x[POS_Y, :],
        color="red",
        lw=1.5,
        label="Boat trajectory",
    )
    ax_traj.set_xlabel("$x_g$ / m")
    ax_traj.set_ylabel("$y_g$ / m")
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.grid(True, alpha=0.35)
    ax_traj.legend(loc="best", fontsize=9)

    ws = float(getattr(wind, "strength", 0.0))
    wdir = math.atan2(float(wind.y), float(wind.x))
    wave_obj = wave_env if wave_env is not None else (
        environment[WAVE] if WAVE < len(environment) else None
    )
    wave_speed, wave_dir = _wave_speed_direction(wave_obj)

    xlim = ax_traj.get_xlim()
    ylim = ax_traj.get_ylim()
    xw = xlim[1] - xlim[0]
    yh = ylim[1] - ylim[0]
    span = builtins.max(float(xw), float(yh), 1.0)
    arrow_len = 0.10 * span
    # Left of center so arrows do not sit on trajectories or the speed box (right).
    x_arr = float(xlim[0] + 0.28 * xw)
    y_wind = float(ylim[0] + 0.78 * yh)
    y_wave = float(ylim[0] + 0.22 * yh)

    ax_traj.text(
        0.97,
        0.5,
        "Wind: %.1f m/s\nWave: %.1f m/s" % (ws, wave_speed),
        transform=ax_traj.transAxes,
        ha="right",
        va="center",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="0.75"),
        zorder=16,
    )
    _draw_fixed_direction_arrow(ax_traj, wdir, (x_arr, y_wind), arrow_len, color="#2ca02c")
    _draw_fixed_direction_arrow(ax_traj, wave_dir, (x_arr, y_wave), arrow_len, color="#1f77b4")

    tip_wy = float(y_wind + arrow_len * math.sin(wdir))
    tip_xy = float(y_wave + arrow_len * math.sin(wave_dir))

    ax_traj.text(
        x_arr,
        builtins.max(float(y_wind), tip_wy) + 0.045 * yh,
        "Wind",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#2ca02c",
        zorder=16,
        clip_on=False,
    )
    ax_traj.text(
        x_arr,
        builtins.min(float(y_wave), tip_xy) - 0.055 * yh,
        "Wave",
        ha="center",
        va="top",
        fontsize=9,
        color="#1f77b4",
        zorder=16,
        clip_on=False,
    )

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
    
    # Cross-track error: perpendicular distance to path polyline (not nearest vertex).
    traj_xy = np.asarray(global_trajectory, dtype=float)[:, :2]
    path_closed = _infer_polyline_closed(traj_xy)
    tracking_error = np.zeros(len(t))
    for i in range(len(t)):
        tracking_error[i] = _cross_track_polyline(
            traj_xy, x[POS_X, i], x[POS_Y, i], path_closed
        )
    
    fig_error, ax_error = plot_series(t, tracking_error, xlabel='Time (s)', ylabel='Cross-track error (m)', label='Polyline cross-track')
    ax_error.legend()
    
    # Wind speed time series
    fig_wind = None
    if wind_log is not None and np.asarray(wind_log).shape[0] == len(t):
        wl = np.asarray(wind_log, dtype=float)
        fig_wind, ax_wind = plot_series(t, wl[:, 0], xlabel='Time (s)', ylabel='Wind speed (m/s)', label='True wind')
        if apparent_wind_log is not None and np.asarray(apparent_wind_log).shape[0] == len(t):
            awl = np.asarray(apparent_wind_log, dtype=float)
            fig_wind, ax_wind = plot_series(
                t, awl[:, 0], xlabel='Time (s)', ylabel='Wind speed (m/s)',
                label='Apparent wind', fig=fig_wind, ax=ax_wind, legend=True,
            )
        ax_wind.legend()
    elif wind is not None:
        ws = float(getattr(wind, 'strength', 0.0))
        fig_wind, ax_wind = plot_series(
            t, np.full(len(t), ws), xlabel='Time (s)', ylabel='Wind speed (m/s)', label='True wind (constant)',
        )
        ax_wind.legend()
    
    # Rudder command plot
    rudder_deg = r * 180 / pi
    fig_rudder, ax_rudder = plot_series(t, rudder_deg, xlabel='Time / s', ylabel='Rudder Angle / degree', label='Rudder Command')
    ax_rudder.legend()
    
    # Sail command plot
    sail_deg = sail * 180 / pi
    fig_sail, ax_sail = plot_series(t, sail_deg, xlabel='Time / s', ylabel='Sail Angle / degree', label='Sail Command')
    ax_sail.legend()
    
    if save: 
        _save_fig_ieee(fig_heading, 'heading', append)
        _save_fig_ieee(fig_ang, 'angles', append)
        _save_fig_ieee(fig_speed, 'speeds', append)
        _save_fig_ieee(fig_traj, 'trajectories', append)
        _save_fig_ieee(fig_error, 'tracking_error', append)
        _save_fig_ieee(fig_rudder, 'rudder_command', append)
        _save_fig_ieee(fig_sail, 'sail_command', append)
        if fig_wind is not None:
            _save_fig_ieee(fig_wind, 'wind_speed', append)
        print('IEEE figures saved -> figs/ieee/')
        
    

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
    
def _wrap_pi(a):
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


# Max waypoints used by guidance/MPC per step (dense paths are downsampled for speed).
MAX_CONTROL_TRAJ_POINTS = 5000


def _polyline_edge_lengths(traj_xy: np.ndarray, closed: bool) -> np.ndarray:
    """Chord lengths for each segment; closed adds edge (N-1)->0."""
    traj_xy = np.asarray(traj_xy, dtype=float)
    n = traj_xy.shape[0]
    if n < 2:
        return np.array([], dtype=float)
    if closed:
        j = (np.arange(n) + 1) % n
        d = traj_xy[j] - traj_xy
    else:
        d = np.diff(traj_xy, axis=0)
    return np.linalg.norm(d, axis=1)


class _PolylineGeom:
    """Precomputed polyline arrays for fast projection / arc-length queries."""

    __slots__ = ("traj", "closed", "lens", "cum_starts", "cum_ends", "perim", "n", "sj_idx")

    def __init__(self, traj_xy: np.ndarray, closed: bool):
        self.traj = np.asarray(traj_xy, dtype=float)
        self.closed = bool(closed)
        self.n = int(self.traj.shape[0])
        self.lens = _polyline_edge_lengths(self.traj, self.closed)
        self.cum_starts = np.concatenate([[0.0], np.cumsum(self.lens[:-1])]) if self.lens.size else np.array([0.0])
        self.cum_ends = self.cum_starts + self.lens if self.lens.size else np.array([0.0])
        self.perim = float(np.sum(self.lens))
        if self.closed:
            self.sj_idx = (np.arange(len(self.lens)) + 1) % self.n
        else:
            self.sj_idx = np.arange(1, len(self.lens) + 1)


def _prepare_polyline_geometry(traj_xy: np.ndarray, closed: bool) -> _PolylineGeom:
    return _PolylineGeom(traj_xy, closed)


def _downsample_trajectory(traj_xy: np.ndarray, max_points: int) -> np.ndarray:
    traj_xy = np.asarray(traj_xy, dtype=float)
    n = traj_xy.shape[0]
    if n <= max_points:
        return traj_xy
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    return traj_xy[idx]


def _project_point_on_polyline_geom(geom: _PolylineGeom, px: float, py: float):
    """Vectorized orthogonal projection. Returns (s_arc, seg_idx, u_on_seg)."""
    if geom.lens.size == 0:
        return 0.0, 0, 0.0
    ax = geom.traj[: len(geom.lens), 0]
    ay = geom.traj[: len(geom.lens), 1]
    bx = geom.traj[geom.sj_idx, 0]
    by = geom.traj[geom.sj_idx, 1]
    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay
    denom = abx * abx + aby * aby
    u = np.zeros_like(denom)
    mask = denom > 1e-18
    u[mask] = (apx[mask] * abx[mask] + apy[mask] * aby[mask]) / denom[mask]
    u = np.clip(u, 0.0, 1.0)
    qx = ax + u * abx
    qy = ay + u * aby
    d2 = (px - qx) ** 2 + (py - qy) ** 2
    si = int(np.argmin(d2))
    best_s = float(geom.cum_starts[si] + u[si] * geom.lens[si])
    return best_s, si, float(u[si])


def _point_at_arc_length_geom(geom: _PolylineGeom, s: float):
    """Return (x, y, mpc_ref_idx) at arc length ``s``."""
    if geom.perim < 1e-9:
        return float(geom.traj[0, 0]), float(geom.traj[0, 1]), 0
    if geom.closed:
        s = float(s) % geom.perim
    else:
        s = float(builtins.min(builtins.max(0.0, s), geom.perim))
    si = int(np.searchsorted(geom.cum_ends, s, side="right") - 1)
    si = builtins.max(0, builtins.min(si, len(geom.lens) - 1))
    seg_start = float(geom.cum_starts[si])
    u = (s - seg_start) / float(geom.lens[si]) if geom.lens[si] > 1e-12 else 0.0
    u = builtins.max(0.0, builtins.min(1.0, u))
    ax, ay = float(geom.traj[si, 0]), float(geom.traj[si, 1])
    sj = int(geom.sj_idx[si])
    bx, by = float(geom.traj[sj, 0]), float(geom.traj[sj, 1])
    return ax + u * (bx - ax), ay + u * (by - ay), sj % geom.n


def _tangent_heading_at_arc_length_geom(geom: _PolylineGeom, s: float, ds: float = 2.0):
    x0, y0, _ = _point_at_arc_length_geom(geom, s)
    x1, y1, _ = _point_at_arc_length_geom(geom, s + float(ds))
    return math.atan2(float(y1) - float(y0), float(x1) - float(x0))


def _infer_polyline_closed(traj_xy: np.ndarray) -> bool:
    """Heuristic: closed loops have a small seam gap vs open B-spline legs."""
    traj_xy = np.asarray(traj_xy, dtype=float)
    n = traj_xy.shape[0]
    if n < 4:
        return False
    d_end = math.hypot(float(traj_xy[0, 0] - traj_xy[-1, 0]), float(traj_xy[0, 1] - traj_xy[-1, 1]))
    lens_o = _polyline_edge_lengths(traj_xy, closed=False)
    p_open = float(np.sum(lens_o)) if lens_o.size else 0.0
    if p_open < 1e-6:
        return False
    return d_end < builtins.max(40.0, 0.08 * p_open)


def _project_point_on_polyline(traj_xy: np.ndarray, px: float, py: float, closed: bool):
    """
    Orthogonal projection of (px,py) onto polyline. Returns (s_arc, seg_idx, u_on_seg)
    where s_arc is distance along polyline from vertex 0, seg_idx is segment index,
    u_on_seg in [0,1] parameter from traj_xy[seg_idx] toward next vertex.
    """
    geom = _prepare_polyline_geometry(traj_xy, closed)
    s, seg, u = _project_point_on_polyline_geom(geom, px, py)
    return s, seg, u


def _align_arc_to_forward_progress(s_raw: float, s_prev: float, perim: float) -> float:
    """
    On a closed loop, orthogonal projection can land on the wrong lap/segment.
    Pick s_raw + k*perim (k in {-1,0,1}) with smallest forward arc length from s_prev.
    """
    if perim < 1e-9:
        return float(s_raw)
    best_cand = float(s_raw)
    best_fwd = float("inf")
    for k in (-1, 0, 1):
        cand = float(s_raw) + float(k) * perim
        fwd = (cand - float(s_prev)) % perim
        if fwd < best_fwd:
            best_fwd = fwd
            best_cand = cand
    return best_cand


def _tangent_heading_at_arc_length(
    traj_xy: np.ndarray, lens: np.ndarray, s: float, closed: bool, ds: float = 2.0
) -> float:
    """Path tangent heading [rad] at arc length ``s`` (forward along stored polyline order)."""
    x0, y0, _ = _point_at_arc_length(traj_xy, lens, s, closed)
    x1, y1, _ = _point_at_arc_length(traj_xy, lens, s + float(ds), closed)
    return math.atan2(float(y1) - float(y0), float(x1) - float(x0))


def _point_at_arc_length(traj_xy: np.ndarray, lens: np.ndarray, s: float, closed: bool):
    """Return (x, y, mpc_ref_idx) at arc length ``s`` from start of polyline (vertex 0)."""
    traj_xy = np.asarray(traj_xy, dtype=float)
    n = traj_xy.shape[0]
    n_seg = len(lens)
    perim = float(np.sum(lens))
    if perim < 1e-9:
        return float(traj_xy[0, 0]), float(traj_xy[0, 1]), 0
    cum_starts = np.concatenate([[0.0], np.cumsum(lens[:-1])])
    if closed:
        s = float(s) % perim
    else:
        s = float(builtins.min(builtins.max(0.0, s), perim))
    for si in range(n_seg):
        seg_start = float(cum_starts[si])
        seg_end = seg_start + float(lens[si])
        if s <= seg_end + 1e-9:
            u = (s - seg_start) / lens[si] if lens[si] > 1e-12 else 0.0
            u = builtins.max(0.0, builtins.min(1.0, u))
            ax, ay = float(traj_xy[si, 0]), float(traj_xy[si, 1])
            sj = (si + 1) % n if closed else si + 1
            bx, by = float(traj_xy[sj, 0]), float(traj_xy[sj, 1])
            lx = ax + u * (bx - ax)
            ly = ay + u * (by - ay)
            return lx, ly, int(sj % n)
    sj = n - 1
    return float(traj_xy[sj, 0]), float(traj_xy[sj, 1]), int(sj)


def _lookahead_polyline_target(
    geom: _PolylineGeom,
    px: float,
    py: float,
    lookahead_dist: float,
    s_progress: float | None = None,
    s_cap: float | None = None,
):
    """
    Project onto polyline, advance ``lookahead_dist`` along arc length.
    Returns (lx, ly, mpc_ref_idx, s_proj, s_lo, ref_heading_tangent).
    """
    if geom.lens.size == 0:
        return float(geom.traj[0, 0]), float(geom.traj[0, 1]), 0, 0.0, 0.0, 0.0
    perim = geom.perim

    s_proj, _, _ = _project_point_on_polyline_geom(geom, px, py)
    if geom.closed and s_progress is not None and perim > 1e-9:
        s_proj = _align_arc_to_forward_progress(s_proj, float(s_progress), perim)
    elif not geom.closed and s_progress is not None:
        s_proj = builtins.max(float(s_proj), float(s_progress))

    s_lo = float(s_proj) + float(lookahead_dist)
    if s_cap is not None:
        s_lo = builtins.min(s_lo, float(s_cap))
    if not geom.closed:
        s_lo = builtins.min(s_lo, perim)
    elif s_cap is None:
        s_lo = s_lo % perim if perim > 1e-9 else 0.0

    lx, ly, mpc_idx = _point_at_arc_length_geom(geom, s_lo)
    ref_h = _tangent_heading_at_arc_length_geom(geom, s_lo)
    return lx, ly, int(mpc_idx), float(s_proj), float(s_lo), float(ref_h)


def _forward_path_buffer(
    geom: _PolylineGeom,
    px: float,
    py: float,
    buffer_size: int,
    s_progress: float | None = None,
    advance_threshold_m: float = 10.0,
    s_cap: float | None = None,
):
    """Wrapper around :func:`path_guidance.forward_path_buffer` for ``_PolylineGeom``."""
    from path_guidance import PolylineGeom, forward_path_buffer

    pg = PolylineGeom(
        geom.traj,
        geom.closed,
        geom.lens,
        geom.cum_starts,
        geom.cum_ends,
        geom.perim,
        geom.n,
        geom.sj_idx,
    )
    return forward_path_buffer(
        pg,
        px,
        py,
        buffer_size,
        s_progress,
        advance_threshold_m=advance_threshold_m,
        s_cap=s_cap,
    )


def _mpc_forward_buffer_enabled(path_closed: bool, mpc_tracker) -> bool:
    if mpc_tracker is None:
        return False
    mode = os.environ.get("SAILBOAT_MPC_FORWARD_BUFFER", "auto").strip().lower()
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode in ("0", "false", "no", "off"):
        return False
    return bool(path_closed)


def _mpc_forward_buffer_size() -> int:
    try:
        return max(2, int(os.environ.get("SAILBOAT_MPC_BUFFER_SIZE", "100")))
    except ValueError:
        return 100


def simulate(
    N_steps,
    x,
    t,
    r,
    sail,
    environment,
    controller,
    integrator,
    sampletime,
    sail_sampletime,
    trajectory,
    wind=None,
    predefined_sail_angle=None,
    gust_gen=None,
    reset_interval=None,
    sim_obstacles=False,
    mpc_tracker=None,
    ref_heading_arr=None,
    ref_point_arr=None,
    path_planner=None,
    planner_update_interval=1.0,
    wind_log_arr=None,
    apparent_wind_log_arr=None,
    pid_heading=None,
    pid_sail=None,
    stats_out=None,
    lookahead_time_s=None,
    lookahead_dist_m=None,
    heading_ref="tangent",
):
    """
    If ``ref_point_arr`` is provided (shape: (N_steps+1, 2)), records the polyline lookahead
    target ``(lx, ly)`` each timestep for plotting.
    """
    from path_guidance import crossed_lap_start_vertex
    from simulation import sync_physics_environment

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
    cmd_smooth_alpha = 0.01  # lower -> heavier smoothing
    trajectory = np.asarray(trajectory, dtype=float)
    path_closed = _infer_polyline_closed(trajectory)
    n_traj = int(trajectory.shape[0])
    if n_traj > MAX_CONTROL_TRAJ_POINTS:
        print(
            f"Control loop: downsampled trajectory {n_traj} -> {MAX_CONTROL_TRAJ_POINTS} "
            f"waypoints (use fewer --traj-points for faster runs)."
        )
        trajectory = _downsample_trajectory(trajectory, MAX_CONTROL_TRAJ_POINTS)
    path_geom = _prepare_polyline_geometry(trajectory, path_closed)
    # On closed loops, track forward arc length from vertex 0; reset each lap at first vertex.
    path_s_progress = 0.0 if path_closed else None
    lap_count = 0
    start_xy = (
        float(path_geom.traj[0, 0]),
        float(path_geom.traj[0, 1]),
    )
    lap_capture_m = float(os.environ.get("SAILBOAT_LAP_CAPTURE_M", "25"))
    lap_reset_enabled = os.environ.get("SAILBOAT_LAP_RESET", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )
    checkpoint_tracker = None
    checkpoint_geom = None
    tacking_guidance = os.environ.get("SAILBOAT_TACKING_GUIDANCE", "0").strip().lower() in (
        "1", "true", "yes", "on",
    )
    committed_tack = None
    prev_committed_tack = None
    tack_switch_count = 0
    mpc_debug = False
    mpc_use_forward_buffer = _mpc_forward_buffer_enabled(path_closed, mpc_tracker)
    mpc_buffer_size = _mpc_forward_buffer_size()
    if mpc_use_forward_buffer and not os.environ.get("SAILBOAT_MPC_QUIET"):
        print(
            "MPC forward buffer: %d waypoints along path (SAILBOAT_MPC_BUFFER_SIZE); "
            "no global nearest_waypoint."
            % mpc_buffer_size
        )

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

    sync_physics_environment(environment)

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
        px = float(x[POS_X, i])
        py = float(x[POS_Y, i])

        # Polyline lookahead (heading / plots). MPC uses forward buffer or nearest_waypoint.
        # SMC: sample the path a future time T (or a fixed L) ahead of the projection.
        if lookahead_dist_m is not None:
            lookahead_dist = builtins.max(1.0, float(lookahead_dist_m))
        elif lookahead_time_s is not None:
            lookahead_dist = builtins.max(80.0, float(speed) * float(lookahead_time_s))
        else:
            lookahead_dist = builtins.max(10.0, float(speed) * 5.0)
        s_cap = None
        if checkpoint_tracker is not None and checkpoint_geom is not None:
            s_cap = checkpoint_tracker.target_arc_length(checkpoint_geom, path_s_progress)
        lx, ly, _wp_look, s_proj, s_lo, ref_head_glob = _lookahead_polyline_target(
            path_geom, px, py, lookahead_dist, path_s_progress, s_cap=s_cap
        )
        ref_head_used = float(ref_head_glob)
        if str(heading_ref).strip().lower() == "los":
            dx, dy = float(lx) - px, float(ly) - py
            if math.hypot(dx, dy) > 1e-3:
                ref_head_used = math.atan2(dy, dx)
        if tacking_guidance:
            from path_guidance import (
                point_at_arc_length_geom,
                project_point_on_polyline_geom,
                tangent_heading_at_arc_length_geom,
            )

            nogo_half = math.pi / 4.0
            tack_corridor = 15.0
            s_near, _, _ = project_point_on_polyline_geom(path_geom, px, py)
            t_near = tangent_heading_at_arc_length_geom(path_geom, s_near)
            nx, ny, _ = point_at_arc_length_geom(path_geom, s_near)
            signed_ct = -(px - nx) * math.sin(t_near) + (py - ny) * math.cos(t_near)
            tw = environment[TRUE_WIND] if environment[TRUE_WIND] is not None else wind
            wind_from = float(tw.direction) + math.pi
            if abs(_wrap_pi(ref_head_glob - wind_from)) < nogo_half:
                h_plus = _wrap_pi(wind_from + nogo_half)
                h_minus = _wrap_pi(wind_from - nogo_half)
                if committed_tack is None or abs(signed_ct) > tack_corridor:
                    want = -1.0 if signed_ct > 0.0 else 1.0
                    if want * math.sin(_wrap_pi(h_plus - t_near)) >= want * math.sin(
                        _wrap_pi(h_minus - t_near)
                    ):
                        new_tack = h_plus
                    else:
                        new_tack = h_minus
                    if (
                        prev_committed_tack is not None
                        and abs(_wrap_pi(new_tack - prev_committed_tack)) > math.pi / 3.0
                    ):
                        tack_switch_count += 1
                    committed_tack = new_tack
                    prev_committed_tack = committed_tack
                ref_head_used = float(committed_tack)
            else:
                committed_tack = None
                prev_committed_tack = None
        if checkpoint_tracker is not None and checkpoint_geom is not None:
            from path_guidance import arc_length_at_xy_forward

            cap_info = checkpoint_tracker.update(px, py)
            if cap_info["captured"]:
                s_at = arc_length_at_xy_forward(
                    checkpoint_geom,
                    *checkpoint_tracker.checkpoints[int(cap_info["checkpoint_idx"])],
                    path_s_progress,
                )
                path_s_progress = float(s_at) % max(path_geom.perim, 1e-9)
                visited.clear()
                if not os.environ.get("SAILBOAT_MPC_QUIET"):
                    nxt_x, nxt_y = checkpoint_tracker.current_xy()
                    print(
                        "Checkpoint %d captured -> next target (%.0f, %.0f)"
                        % (int(cap_info["checkpoint_idx"]), nxt_x, nxt_y)
                    )
                if cap_info["lap_completed"]:
                    lap_count += 1
                    if not os.environ.get("SAILBOAT_MPC_QUIET"):
                        print("Lap %d complete (all checkpoints rounded)" % lap_count)
            else:
                path_s_progress = float(s_proj)
        elif (
            path_closed
            and lap_reset_enabled
            and path_s_progress is not None
            and crossed_lap_start_vertex(
                float(path_s_progress),
                float(s_proj),
                path_geom.perim,
                px,
                py,
                start_xy,
                capture_m=lap_capture_m,
            )
        ):
            path_s_progress = float(s_proj) % max(path_geom.perim, 1e-9)
            visited.clear()
            lap_count += 1
            if not os.environ.get("SAILBOAT_MPC_QUIET"):
                print(
                    "Lap %d: reset path progress at first vertex (s=%.1f m)"
                    % (lap_count, path_s_progress)
                )
        else:
            path_s_progress = float(s_proj)
        mpc_traj_local = None
        if mpc_use_forward_buffer:
            mpc_traj_local, next_wp, s_buf = _forward_path_buffer(
                path_geom, px, py, mpc_buffer_size, path_s_progress, s_cap=s_cap
            )
            path_s_progress = float(s_buf)
        else:
            len_wp = int(trajectory.shape[0])
            waypoints_tuples = [(float(pt[0]), float(pt[1])) for pt in trajectory[:, :2]]
            idx, wp = nearest_waypoint([px, py], waypoints_tuples, visited)
            dist_wp = math.hypot(wp[0] - px, wp[1] - py)
            if dist_wp < 10.0:
                next_wp = (int(idx) + 1) % len_wp
            else:
                next_wp = int(idx)
        global_Ref_local = np.array(trajectory[next_wp], dtype=float, copy=True)
        if mpc_traj_local is not None and mpc_traj_local.shape[0] > next_wp:
            global_Ref_local[0] = float(mpc_traj_local[next_wp, 0])
            global_Ref_local[1] = float(mpc_traj_local[next_wp, 1])
        if global_Ref_local.size >= 2:
            global_Ref_local[0] = lx
            global_Ref_local[1] = ly

        if ref_point_arr is not None:
            try:
                ref_point_arr[i, 0] = float(lx)
                ref_point_arr[i, 1] = float(ly)
            except Exception:
                pass
        # record scalar reference heading for plotting / analysis
        if ref_heading_arr is not None:
            try:
                ref_heading_arr[i] = ref_head_used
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

        if hasattr(controller, "set_plant_context"):
            controller.set_plant_context(x[:, i], environment, current_time)
        cte_signed = 0.0
        if getattr(controller, "cascade", False):
            try:
                geom = _prepare_polyline_geometry(np.asarray(trajectory, dtype=float), False)
                s_proj, _, _ = _project_point_on_polyline_geom(
                    geom, float(x[POS_X, i]), float(x[POS_Y, i])
                )
                # Signed CTE (+ left of tangent), matching the RL env path frame.
                from path_guidance import (
                    point_at_arc_length_geom,
                    tangent_heading_at_arc_length_geom,
                )
                qx, qy, _ = point_at_arc_length_geom(geom, float(s_proj))
                th = float(tangent_heading_at_arc_length_geom(geom, float(s_proj)))
                cte_signed = float(
                    -math.sin(th) * (float(x[POS_X, i]) - float(qx))
                    + math.cos(th) * (float(x[POS_Y, i]) - float(qy))
                )
            except Exception:
                cte_signed = 0.0
        PI_controller = controller.control(
            ref_head_used,
            x[YAW, i],
            x[YAW_RATE, i],
            speed,
            x[ROLL, i],
            drift_angle=drift,
            cross_track=cte_signed,
        )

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
        
        # MPC: forward buffer, path-planner segment, or full global trajectory
        if local_waypoints is not None:
            traj_np = np.asarray(local_waypoints, dtype=float)
        elif mpc_traj_local is not None:
            traj_np = mpc_traj_local
        else:
            traj_np = np.asarray(trajectory, dtype=float)
        
        #print("Rudder Control - MPC", rudder_cmd, " Heading Control - PI", PI_controller)
        # use the (possibly gust-perturbed) true wind from the environment
        current_wind = environment[TRUE_WIND] if environment[TRUE_WIND] is not None else wind
        apparent_wind = calculate_apparent_wind(x[YAW, i], x[VEL_X, i], x[VEL_Y, i], current_wind, x[ROLL, i])
        if wind_log_arr is not None:
            try:
                wind_log_arr[i, 0] = float(current_wind.strength)
                wind_log_arr[i, 1] = float(math.degrees(current_wind.direction))
            except Exception:
                pass
        if apparent_wind_log_arr is not None:
            apparent_wind_log_arr[i, 0] = float(apparent_wind.speed)
            apparent_wind_log_arr[i, 1] = float(apparent_wind.angle)
        # Call MPC tracker (if provided) to compute optimal rudder/sail commands
        mpc_yaw = None  # Initialize to avoid UnboundLocalError
        if mpc_tracker is not None:
            try:
                _mpc_kw = {}
                if getattr(mpc_tracker.cfg, "reference_mode", "waypoint") == "arclength":
                    if mpc_traj_local is not None:
                        _mpc_kw = dict(
                            s_path_start=0.0,
                            path_closed=False,
                            speed_hint=speed,
                        )
                    else:
                        _mpc_kw = dict(
                            s_path_start=s_lo,
                            path_closed=path_closed,
                            speed_hint=speed,
                        )
                rudder_cmd_mpc, sail_cmd_mpc, ok, mpc_yaw = mpc_tracker.solve(
                    traj_np,
                    int(next_wp),
                    environment,
                    current_time,
                    True,
                    x[:, i],
                    **_mpc_kw,
                )
                if mpc_debug:
                    print("Next WP:", next_wp, trajectory[next_wp])
                    print("Current State:", x[:, i])
                    print("Rudder Command MPC:", rudder_cmd_mpc)
                    print("Sail Command MPC:", sail_cmd_mpc)
                    print("MPC Yaw:", mpc_yaw)
                    print("MPC OK:", ok)
                    print("Relative Heading with wind direction:", x[YAW, i] - apparent_wind.angle)
                if ok:
                    rudder_cmd = rudder_cmd_mpc
                    sail_cmd = sail_cmd_mpc
            except Exception as e:
                if mpc_debug:
                    print("MPC Error:", e)
                    print("MPC Error Type:", type(e))
                    print("MPC Error Message:", str(e))

        # Non-MPC baseline: heading PI (``heading_controller``) or explicit ``LinearHeadingPID``.
        if mpc_tracker is None:
            if pid_heading is not None:
                rudder_cmd = pid_heading.rudder_command(
                    ref_head_glob,
                    x[YAW, i],
                    x[YAW_RATE, i],
                    speed,
                    x[ROLL, i],
                    drift_angle=drift,
                )
            else:
                rudder_cmd = PI_controller

        if i % int(sail_sampletime / sampletime) == 0:
            direct_sail = sail_angle(apparent_wind.angle, apparent_wind.speed, SAIL_STRETCHING)
            if (
                mpc_tracker is None
                and predefined_sail_angle is None
                and pid_sail is not None
            ):
                from simulation import SAIL_STATE

                meas_sail = (
                    float(x[SAIL_STATE, i])
                    if actor_dynamics
                    else float(environment[SAIL_ANGLE])
                )
                sail_cmd = pid_sail.sail_command(float(direct_sail), meas_sail)
            elif mpc_tracker is None and predefined_sail_angle is None:
                sail_cmd = float(direct_sail)
        else:
            direct_sail = environment[SAIL_ANGLE]
            direct_sail = sail_angle(apparent_wind.angle, apparent_wind.speed, SAIL_STRETCHING)
            # origin/main: hold last applied actuators between sail sample steps
            rudder_cmd = environment[RUDDER_ANGLE]
            sail_cmd = environment[SAIL_ANGLE]
        ##sail_opt = sail_angle_optimal(apparent_wind.angle, x[VEL_X, i], x[VEL_Y, i], x[ROLL, i])
        sync_physics_environment(environment)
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
    # If we recorded followed reference points, avoid leaving the last entry at (0,0)
    # (which can look like the boat "targets origin" on the plot).
    if ref_point_arr is not None and N_steps > 0:
        try:
            ref_point_arr[N_steps, :] = ref_point_arr[N_steps - 1, :]
        except Exception:
            pass
    if wind_log_arr is not None and N_steps > 0:
        try:
            wind_log_arr[N_steps, :] = wind_log_arr[N_steps - 1, :]
        except Exception:
            pass
    if apparent_wind_log_arr is not None and N_steps > 0:
        try:
            apparent_wind_log_arr[N_steps, :] = apparent_wind_log_arr[N_steps - 1, :]
        except Exception:
            pass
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
        
    if stats_out is not None:
        stats_out["n_tacks"] = int(tack_switch_count)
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
