"""
Standalone linear sailboat simulation (``linear_standalone``).

**Controller:** ``LinearMPCFromYAML`` only — discrete YAML LTI plant via ``run.simulate``
(``linear_plant='yaml_lti'``, ``linear_control='mpc'``). No PID stack, no constant-actuator
shortcut, and no alternate heading controllers.

Trajectory: build with ``generate_global_trajectory`` (``--path-id`` or ``SAILBOAT_PATH_ID``,
default 1). Reference polyline has **N** samples along arc length
(default **10000**, or env ``SAILBOAT_TRAJ_POINTS``, or ``--traj-points N``).

Full nonlinear simulation: ``python run.py``. Linear MPC YAML: ``python run_linear.py``.

Optional **command smoothing** (low-pass on rudder and/or sail before the plant step):
``--command-smooth-alpha`` or per-actuator overrides; passed through to ``simulate``.

**Waves on YAML-LTI:** JONSWAP can still populate the environment; kinematic surface displacement
is off by default (``waves.linear_disp_scale: 0``) unless set in YAML.
"""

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

import os

from numpy import *
import numpy as np
import matplotlib

matplotlib.use('TkAgg')  # Or 'Qt5Agg' if you installed PyQt5
import matplotlib.pyplot as plt

from collections import namedtuple
import csv

import mpc_linear_from_yaml as mpc_yaml

from generate_global_traj import generate_global_trajectory

from run import (
    simulate,
    init_data_arrays,
    TimeOnlyIntegrator,
    plots_maneuvers,
)


class _YamlLinearMpcFallback:
    """Rudder reference used only if ``LinearMPCFromYAML.solve`` fails (same API as ``heading_controller``)."""

    def __init__(self, sampletime):
        self.sampletime = float(sampletime)

    def calculate_controller_params(self, *args, **kwargs):
        pass

    def control(self, ref_head_glob, yaw, yaw_rate, speed, roll, drift_angle=0.0):
        return 0.0


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            'Standalone linear sailboat: YAML LTI plant + LinearMPCFromYAML only. '
            'Command smoothing: --command-smooth-alpha (0=off); per-actuator: '
            '--command-smooth-alpha-rudder / --command-smooth-alpha-sail.'
        )
    )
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
        help='Number of reference waypoints along the path. '
        'Default: env SAILBOAT_TRAJ_POINTS or 10000.',
    )
    parser.add_argument('--tag', default=None, help='Suffix for Inputs_linear_<tag>.csv and fig append.')
    parser.add_argument(
        '--no-show',
        action='store_true',
        help='Do not open matplotlib windows (batch/headless). Figures are still saved under figs/ '
        'when save=True (default). Omit this flag to display plots interactively.',
    )
    parser.add_argument(
        '--quiet-steps',
        action='store_true',
        help='Do not print per-step rudder and sail commands (can be very long).',
    )

    def _smooth_alpha_type(s):
        v = float(s)
        if not (0.0 <= v <= 1.0):
            raise argparse.ArgumentTypeError('command_smooth_alpha must be in [0, 1]')
        return v

    parser.add_argument(
        '--command-smooth-alpha',
        type=_smooth_alpha_type,
        default=0.01,
        metavar='ALPHA',
        help='Low-pass: u_filt = alpha*u_prev + (1-alpha)*u_cmd each step (rudder and sail). '
        'Larger alpha => stronger smoothing. 0=off, 1=freeze at initial trim. Default 0.01.',
    )
    parser.add_argument(
        '--command-smooth-alpha-rudder',
        type=_smooth_alpha_type,
        default=None,
        metavar='A',
        help='Low-pass weight for rudder only [0,1]. Omit to use --command-smooth-alpha for rudder.',
    )
    parser.add_argument(
        '--command-smooth-alpha-sail',
        type=_smooth_alpha_type,
        default=None,
        metavar='A',
        help='Low-pass weight for sail only [0,1]. Omit to use --command-smooth-alpha for sail.',
    )
    args = parser.parse_args()
    traj, _, _ = generate_global_trajectory(
        N=args.traj_points,
        path_selected=args.path_id,
    )
    _pid = int(args.path_id) if args.path_id is not None else int(os.environ.get('SAILBOAT_PATH_ID', '1'))
    print(
        'Reference trajectory: path_id=%d, N_waypoints=%d.'
        % (_pid, len(traj))
    )
    scenario_linear_yaml_mpc(
        save=True,
        output_tag=args.tag,
        print_each_step=not args.quiet_steps,
        command_smooth_alpha=args.command_smooth_alpha,
        command_smooth_alpha_rudder=args.command_smooth_alpha_rudder,
        command_smooth_alpha_sail=args.command_smooth_alpha_sail,
        global_trajectory=traj,
    )
    if args.no_show:
        print(
            'Note: --no-show: no plot windows were opened. '
            'Figures were written to figs/ (e.g. trajectories*_linear*.png). '
            'Run without --no-show to show windows, or open those PNG files.'
        )
    else:
        plt.show()


def scenario_linear_yaml_mpc(
    save=False,
    output_tag=None,
    print_each_step=True,
    command_smooth_alpha=0.01,
    command_smooth_alpha_rudder=None,
    command_smooth_alpha_sail=None,
    global_trajectory=None,
):
    """YAML LTI plant + ``LinearMPCFromYAML`` via ``run.simulate`` (``linear_standalone``)."""
    if global_trajectory is None:
        from run import global_traj as global_trajectory
    _tag = output_tag
    if _tag is None:
        _tag = os.environ.get('SAILBOAT_RUN_TAG', '').strip()
    n_states = 12
    if actor_dynamics:
        n_states = 14

    try:
        wind_strength_cfg = param_dict['simulator']['initial'].get('wind_strength', 5.0)
        wind_direction_cfg = param_dict['simulator']['initial'].get('wind_direction', 90.0)
        wind_direction_rad = wind_direction_cfg * pi / 180.0
        wind_x = wind_strength_cfg * np.cos(wind_direction_rad)
        wind_y = wind_strength_cfg * np.sin(wind_direction_rad)
        wind = TrueWind(wind_x, wind_y, wind_strength_cfg, wind_direction_rad)
    except Exception:
        wind = TrueWind(0, 5, 5, pi / 2)

    try:
        init_rud = float(param_dict['simulator']['initial'].get('rudder_angle', 0.0))
        init_sail = float(param_dict['simulator']['initial'].get('sail_angle', 0.0))
    except Exception:
        init_rud, init_sail = 0.0, 0.0
    environment[RUDDER_ANGLE] = init_rud
    environment[SAIL_ANGLE] = init_sail

    try:
        wave_direction_cfg = param_dict['simulator']['initial'].get('wave_direction', 0.0)
        wave_length_cfg = param_dict['simulator']['initial'].get('wave_length', 2.0)
        wave_amplitude_cfg = param_dict['simulator']['initial'].get('wave_amplitude', 0.0)
        environment[WAVE] = Wave(wave_length_cfg, wave_direction_cfg, wave_amplitude_cfg)
    except Exception:
        environment[WAVE] = Wave(0.01, 0, 0)

    try:
        water_current_speed_cfg = param_dict['simulator']['initial'].get('water_current_speed', 0.0)
        water_current_direction_cfg = param_dict['simulator']['initial'].get('water_current_direction', 0.0)
        water_current_direction_rad = water_current_direction_cfg * pi / 180.0
        water_current_x = water_current_speed_cfg * np.cos(water_current_direction_rad)
        water_current_y = water_current_speed_cfg * np.sin(water_current_direction_rad)
        water_current = namedtuple('WaterCurrent', 'x, y, speed, direction')(
            water_current_x, water_current_y, water_current_speed_cfg, water_current_direction_rad
        )
        environment[WATER_CURRENT] = water_current
    except Exception:
        water_current = namedtuple('WaterCurrent', 'x, y, speed, direction')(0, 0, 0.0, 0.0)
        environment[WATER_CURRENT] = water_current

    sim_wave = True
    sim_obstacles = False

    if sim_obstacles:
        obs1 = Obstacle_Object(
            init_pos=(100.0, 50.0), init_vel=(0.0, 0.0), radius=50.0, type="Obj1", color=(255, 0, 0), acc=(0.0, -0.0)
        )
        obs2 = Obstacle_Object(init_pos=(10.0, 10.0), init_vel=(0.05, -0.05), radius=70.0, type="Obj2", color=(0, 255, 0), acc=(0.0, 0.0))
        obs3 = Obstacle_Object(init_pos=(150.0, 150.0), init_vel=(0.0, 0.0), radius=60.0, type="Obj3", color=(0, 0, 255), acc=(0.0, 0.0))
        obs4 = Obstacle_Object(init_pos=(250.0, 135.0), init_vel=(-0.1, -0.1), radius=20.0, type="Obj4", color=(125, 125, 0), acc=(0.0, 0.0))
        obs5 = Obstacle_Object(init_pos=(450.0, 150.0), init_vel=(-0.1, 0.2), radius=15.0, type="Obj5", color=(240, 25, 25), acc=(0.0, 0.0))
        obs6 = Obstacle_Object(init_pos=(35.0, 100.0), init_vel=(0.0, 0.0), radius=30.0, type="Obj6", color=(125, 0, 55), acc=(0.0, 0.0))
        obs7 = Obstacle_Object(init_pos=(40.0, 70.0), init_vel=(0.0, 0.0), radius=40.0, type="Obj7", color=(100, 120, 0), acc=(0.0, 0.0))
        obs8 = Obstacle_Object(init_pos=(350.0, 350.0), init_vel=(0.0, 0.0), radius=50.0, type="Obj8", color=(200, 100, 5), acc=(0.0, 0.0))
        obstacles = [obs1, obs2, obs3, obs4, obs5, obs6, obs7, obs8]
        environment[OBSTACLES] = obstacles

    waves_cfg = {}
    use_jonswap_wave = False
    if sim_wave:
        if JONSWAP is not None:
            try:
                waves_cfg = param_dict['simulator']['initial'].get('waves', {})
            except Exception:
                waves_cfg = {}

            wind_speed_cfg = waves_cfg.get('wind_speed', 5.0)
            gamma_cfg = waves_cfg.get('gamma', 3.3)
            num_components_cfg = waves_cfg.get('num_components', 256)
            seed_cfg = waves_cfg.get('seed', None)
            wave_dir_rad = float(param_dict['simulator']['initial'].get('wave_direction', 0.0)) * pi / 180.0

            pm = JONSWAP(
                wind_speed=wind_speed_cfg,
                wind_dir=wave_dir_rad,
                gamma=gamma_cfg,
                num_components=num_components_cfg,
                seed=seed_cfg,
            )
            environment[WAVE] = pm
            use_jonswap_wave = True
        else:
            environment[WAVE] = Wave(length=1.0, amplitude=0.05, direction=0)
        append = "_wave"
    else:
        append = ""
    environment[TRUE_WIND] = wind

    t_end = 1000.0
    print("Wind:Direction", wind.direction)
    sampletime = 0.1
    sail_sampletime = 0.5
    N_steps = int(t_end / sampletime)

    x0 = zeros(n_states)
    x0[VEL_X] = 0.0
    if actor_dynamics:
        x0[SAIL_STATE] = 48 * pi / 180

    gust_gen = None
    try:
        gusts_cfg = param_dict['simulator']['initial'].get('gusts', {})
    except Exception:
        gusts_cfg = {}
    if GustGenerator is not None and gusts_cfg.get('enabled', False):
        gust_gen = GustGenerator(
            tau=gusts_cfg.get('tau', 5.0), sigma=gusts_cfg.get('sigma', 1.0), seed=gusts_cfg.get('seed', None)
        )

    reset_interval = gusts_cfg.get('reset_interval', 20.0) if isinstance(gusts_cfg, dict) else 20.0

    LINEAR_PLANT_YAML_LTI = True
    _lp = 'yaml_lti' if LINEAR_PLANT_YAML_LTI else 'hybrid'

    try:
        linear_disp_scale_cfg = float(waves_cfg.get('linear_disp_scale', 0.0))
    except (TypeError, ValueError):
        linear_disp_scale_cfg = 0.0
    linear_wave_disp_scale_run = (
        linear_disp_scale_cfg if (use_jonswap_wave and _lp == 'yaml_lti') else 0.0
    )

    _mpc_ref = os.environ.get('SAILBOAT_MPC_REFERENCE', 'waypoint').strip().lower()
    if _mpc_ref not in ('waypoint', 'arclength'):
        _mpc_ref = 'waypoint'
    mpc_cfg = mpc_yaml.LinearMPCConfig(horizon=50, dt=sampletime, reference_mode=_mpc_ref)
    mpc_tracker = mpc_yaml.LinearMPCFromYAML(mpc_cfg)

    x, t, r, sail, ref_heading = init_data_arrays(n_states, N_steps, x0)
    rudder_cmd_pre = np.zeros(N_steps + 1)
    sail_cmd_pre = np.zeros(N_steps + 1)
    integrator_linear = TimeOnlyIntegrator(x0)
    integrator_linear.set_initial_value(x0, 0.0)
    controller_linear = _YamlLinearMpcFallback(sampletime)

    def _simulate_linear_with_command_smooth(*args, **kwargs):
        kwargs['command_smooth_alpha'] = command_smooth_alpha
        kwargs['command_smooth_alpha_rudder'] = command_smooth_alpha_rudder
        kwargs['command_smooth_alpha_sail'] = command_smooth_alpha_sail
        return simulate(*args, **kwargs)

    x, t, separation, keel, sail_force, sail, r, obstacle_pos, _ = _simulate_linear_with_command_smooth(
        N_steps,
        x,
        t,
        r,
        sail,
        environment,
        controller_linear,
        integrator_linear,
        sampletime,
        sail_sampletime,
            global_trajectory,
        wind,
        None,
        gust_gen,
        reset_interval,
        sim_obstacles,
            mpc_tracker,
            ref_heading,
            linear_standalone=True,
        linear_control='mpc',
        pid_heading=None,
        pid_sail=None,
        linear_plant=_lp,
        rudder_cmd_pre_smooth=rudder_cmd_pre,
        sail_cmd_pre_smooth=sail_cmd_pre,
        sail_reference_vx_wind=None,
        linear_wave_disp_scale=linear_wave_disp_scale_run,
    )

    print("Linear (standalone) simulation done (plant=%s, LinearMPCFromYAML; no FIFO delay)." % _lp)
    print(
        'Command smooth alpha: shared=%r rudder_override=%r sail_override=%r (resolved inside simulate)'
        % (command_smooth_alpha, command_smooth_alpha_rudder, command_smooth_alpha_sail)
    )
    print('Driver: run.simulate + mpc_linear_from_yaml.LinearMPCFromYAML')
    print(
        "Position (m): start x=%.12g, y=%.12g | end x=%.12g, y=%.12g | Δx=%.12g, Δy=%.12g"
        % (
            x[POS_X, 0],
            x[POS_Y, 0],
            x[POS_X, -1],
            x[POS_Y, -1],
            x[POS_X, -1] - x[POS_X, 0],
            x[POS_Y, -1] - x[POS_Y, 0],
        )
    )

    if print_each_step:
        print('rudder_cmd[rad]  sail_cmd[rad]')
        for i in range(N_steps + 1):
            print('%.12g  %.12g' % (r[i], sail[i]))

    _csv = 'Inputs_linear.csv' if not _tag else 'Inputs_linear_%s.csv' % _tag
    with open(_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Time', 'X Position', 'Y Position', 'Heading', 'Rudder Angle', 'Sail Angle'])
        for i in range(N_steps + 1):
            writer.writerow([t[i], x[POS_X, i], x[POS_Y, i], x[YAW, i], r[i], sail[i]])

    _lin_append = append + '_linear' + ('_' + _tag if _tag else '')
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
        append=_lin_append,
        obstacle_positions=obstacle_pos,
        global_trajectory=global_trajectory,
        water_current=environment[WATER_CURRENT],
        x_linear=None,
        rudder_cmd_pre_smooth=rudder_cmd_pre,
        sail_cmd_pre_smooth=sail_cmd_pre,
    )


# Backward-compatible entry point name for scripts that imported the old symbol.
scenario_linear_pid = scenario_linear_yaml_mpc


if __name__ == '__main__':
    main()
