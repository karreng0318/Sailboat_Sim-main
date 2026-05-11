import math
import os

from heading_controller import heading_controller
from generate_global_traj import generate_global_trajectory
from simulation import *
from linearize_systems import solve_partial_linear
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
import numpy as np
from gpu_backend import xp, to_cpu, to_gpu, HAS_CUPY
import builtins
import matplotlib
# Prefer an interactive backend when possible, but always fall back to Agg in headless.
try:
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        matplotlib.use("TkAgg")  # Or 'Qt5Agg' if you installed PyQt5
    else:
        matplotlib.use("Agg")
except Exception:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sail_angle import sail_angle
from time import perf_counter
from trajectory import*
import mpc_linear_from_yaml as mpc_yaml
from yaml_lti_sim import (
    build_discrete_linear_sailboat_model,
    state14_to_state8,
    state8_to_state14_inplace,
)
import csv
from collections import namedtuple

deq = solve
len_wp = 5000 * 2
global_traj, _, _ = generate_global_trajectory()


def run_all_heading_trials():
    """Run the **full nonlinear** plant (``simulation.solve``) with Riccati, then with MRAC.

    Does **not** run ``run_linear``—linear/YAML-LTI uses its own MPC or PID (``run_linear``) and never uses
    ``heading_control`` / MRAC.
    """
    import subprocess
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    py = sys.executable
    steps = [
        [py, os.path.join(here, 'run.py'), '--heading', 'riccati', '--tag', 'riccati', '--no-show'],
        [py, os.path.join(here, 'run.py'), '--heading', 'mrac', '--tag', 'mrac', '--no-show'],
    ]
    for cmd in steps:
        print('Running:', ' '.join(cmd))
        subprocess.run(cmd, cwd=here, check=True)
    print(
        'Done (nonlinear full system only). CSV: Inputs_riccati.csv, Inputs_mrac.csv. '
        'Figures in figs/ with matching suffixes.'
    )


def _read_inputs_csv(path):
    """Load ``Inputs*.csv`` written by ``scenario_1`` / ``run_linear``."""
    t, px, py, yaw, rud, sail = [], [], [], [], [], []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            t.append(float(row['Time']))
            px.append(float(row['X Position']))
            py.append(float(row['Y Position']))
            yaw.append(float(row['Heading']))
            rud.append(float(row['Rudder Angle']))
            sail.append(float(row['Sail Angle']))
    return (
        np.asarray(t),
        np.asarray(px),
        np.asarray(py),
        np.asarray(yaw),
        np.asarray(rud),
        np.asarray(sail),
    )


def plot_three_controller_comparison(src_dir=None, save=True):
    """
    Overlay plots for Riccati nonlinear, MRAC nonlinear, and linear PID (YAML LTI).

    Expects ``Inputs_riccati.csv``, ``Inputs_mrac.csv``, ``Inputs_linear_lti.csv`` in ``src_dir``.
    """
    if src_dir is None:
        src_dir = os.path.dirname(os.path.abspath(__file__))
    triples = [
        (os.path.join(src_dir, 'Inputs_riccati.csv'), 'Nonlinear Riccati', 'C0'),
        (os.path.join(src_dir, 'Inputs_mrac.csv'), 'Nonlinear MRAC', 'C1'),
        (os.path.join(src_dir, 'Inputs_linear_lti.csv'), 'Linear YAML LTI + MPC', 'C2'),
    ]
    series = []
    for path, label, color in triples:
        if not os.path.isfile(path):
            raise FileNotFoundError('Missing %s — run --compare-three first.' % path)
        data = _read_inputs_csv(path)
        series.append((label, color, data))

    if save:
        os.makedirs(os.path.join(src_dir, 'figs'), exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    ax_xy, ax_yaw, ax_rud, ax_sail = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for label, color, (tt, px, py, yaw, rud, sa) in series:
        ax_xy.plot(px, py, color=color, label=label, linewidth=1.2)
        ax_yaw.plot(tt, yaw * 180.0 / np.pi, color=color, label=label, linewidth=1.0)
        ax_rud.plot(tt, rud * 180.0 / np.pi, color=color, label=label, linewidth=1.0)
        ax_sail.plot(tt, sa * 180.0 / np.pi, color=color, label=label, linewidth=1.0)

    ax_xy.set_aspect('equal', adjustable='datalim')
    ax_xy.set_xlabel('X / m')
    ax_xy.set_ylabel('Y / m')
    ax_xy.set_title('Ground track')
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc='best', fontsize=8)

    ax_yaw.set_xlabel('Time / s')
    ax_yaw.set_ylabel('Heading / deg')
    ax_yaw.set_title('Heading')
    ax_yaw.grid(True, alpha=0.3)
    ax_yaw.legend(loc='best', fontsize=8)

    ax_rud.set_xlabel('Time / s')
    ax_rud.set_ylabel('Rudder / deg')
    ax_rud.set_title('Rudder command')
    ax_rud.grid(True, alpha=0.3)
    ax_rud.legend(loc='best', fontsize=8)

    ax_sail.set_xlabel('Time / s')
    ax_sail.set_ylabel('Sail / deg')
    ax_sail.set_title('Sail angle')
    ax_sail.grid(True, alpha=0.3)
    ax_sail.legend(loc='best', fontsize=8)

    fig.suptitle('Three-way controller comparison (same scenario / wind / trajectory)', fontsize=12)
    fig.tight_layout()
    out_png = os.path.join(src_dir, 'figs', 'controller_comparison_three.png')
    if save:
        fig.savefig(out_png, dpi=150)
        print('Saved comparison figure:', out_png)
    return fig


def run_three_controllers_and_compare():
    """Run nonlinear Riccati, nonlinear MRAC, and ``run_linear`` (YAML LTI + LinearMPCFromYAML), then overlay plots."""
    import subprocess
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    py = sys.executable
    steps = [
        [py, os.path.join(here, 'run.py'), '--heading', 'riccati', '--tag', 'riccati', '--no-show'],
        [py, os.path.join(here, 'run.py'), '--heading', 'mrac', '--tag', 'mrac', '--no-show'],
        [py, os.path.join(here, 'run_linear.py'), '--tag', 'lti', '--no-show', '--quiet-steps'],
    ]
    for cmd in steps:
        print('Running:', ' '.join(cmd))
        subprocess.run(cmd, cwd=here, check=True)
    plot_three_controller_comparison(src_dir=here, save=True)
    print(
        'Done. CSV: Inputs_riccati.csv, Inputs_mrac.csv, Inputs_linear_lti.csv; '
        'comparison: figs/controller_comparison_three.png'
    )


def _gui_pick_controller(
    heading=None,
    mpc_nonlinear=False,
    tag=None,
    t_end=None,
    no_show=False,
    rudder_smooth_alpha=None,
    sail_smooth_alpha=None,
):
    """
    Desktop picker for heading mode and MPC type. Returns a dict of kwargs for ``scenario_1``,
    or ``None`` if the user cancels.
    """
    try:
        import tkinter as tk
        from tkinter import ttk, messagebox
    except ImportError:
        print('tkinter is not available; install python3-tk or run without --gui.')
        return None

    out = {}

    root = tk.Tk()
    root.title('Sailboat sim — controller')
    root.resizable(True, False)

    frm = ttk.Frame(root, padding=12)
    frm.grid(row=0, column=0, sticky='nsew')

    ttk.Label(frm, text='Heading (rudder reference)').grid(row=0, column=0, columnspan=2, sticky='w')
    hv = tk.StringVar(value=(heading or 'riccati'))
    for i, (val, lab) in enumerate(
        [('riccati', 'Riccati LQR'), ('mrac', 'MRAC'), ('smc', 'SMC yaw + PI sail (disables YAML MPC)')]
    ):
        ttk.Radiobutton(frm, text=lab, variable=hv, value=val).grid(row=1 + i, column=0, columnspan=2, sticky='w')

    ttk.Separator(frm, orient='horizontal').grid(row=4, column=0, columnspan=2, sticky='ew', pady=8)

    ttk.Label(frm, text='Trajectory MPC').grid(row=5, column=0, columnspan=2, sticky='w')
    mv = tk.StringVar(value='nonlinear' if mpc_nonlinear else 'linear')
    ttk.Radiobutton(frm, text='Linear MPC (from YAML, default)', variable=mv, value='linear').grid(
        row=6, column=0, columnspan=2, sticky='w'
    )
    ttk.Radiobutton(frm, text='Nonlinear MPC (CasADi 14-state tracker)', variable=mv, value='nonlinear').grid(
        row=7, column=0, columnspan=2, sticky='w'
    )

    ttk.Separator(frm, orient='horizontal').grid(row=8, column=0, columnspan=2, sticky='ew', pady=8)

    ttk.Label(frm, text='Output tag (optional, for Inputs_<tag>.csv)').grid(row=9, column=0, sticky='w')
    tv = tk.StringVar(value=(tag or ''))
    ttk.Entry(frm, textvariable=tv, width=28).grid(row=9, column=1, sticky='ew')

    ttk.Label(frm, text='Duration t_end s (blank = script default)').grid(row=10, column=0, sticky='w')
    tev = tk.StringVar(value=('' if t_end is None else str(t_end)))
    ttk.Entry(frm, textvariable=tev, width=28).grid(row=10, column=1, sticky='ew')

    nsv = tk.BooleanVar(value=bool(no_show))
    ttk.Checkbutton(frm, text='Skip plot windows at end (--no-show)', variable=nsv).grid(
        row=11, column=0, columnspan=2, sticky='w', pady=(6, 0)
    )

    def on_run():
        te_raw = tev.get().strip()
        te = None
        if te_raw:
            try:
                te = float(te_raw)
            except ValueError:
                messagebox.showerror('Invalid duration', 't_end must be a number or empty.')
                return
        tag_s = tv.get().strip() or None
        out.clear()
        out['heading_control'] = hv.get()
        out['mpc_nonlinear'] = mv.get() == 'nonlinear'
        out['output_tag'] = tag_s
        out['t_end'] = te
        out['no_show'] = bool(nsv.get())
        out['rudder_smooth_alpha'] = rudder_smooth_alpha
        out['sail_smooth_alpha'] = sail_smooth_alpha
        root.destroy()

    def on_cancel():
        out.clear()
        out['_cancel'] = True
        root.destroy()

    btns = ttk.Frame(frm)
    btns.grid(row=12, column=0, columnspan=2, pady=(12, 0))
    ttk.Button(btns, text='Run simulation', command=on_run).pack(side='left', padx=(0, 8))
    ttk.Button(btns, text='Cancel', command=on_cancel).pack(side='left')

    root.columnconfigure(0, weight=1)
    frm.columnconfigure(1, weight=1)
    root.protocol('WM_DELETE_WINDOW', on_cancel)
    root.mainloop()

    if out.get('_cancel') or not out:
        return None
    out.pop('_cancel', None)
    return out


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Sailboat scenarios: default runs scenario_1 (full nonlinear ODE). '
        'Use --compare-three to run Riccati + MRAC nonlinear and linear PID, then plot overlays.'
    )
    parser.add_argument(
        '--heading',
        choices=['riccati', 'mrac', 'smc'],
        default=None,
        help='Full-system heading only: Riccati LQR, MRAC, or SMC rudder + PID sail (Vx ref; overrides sim_params heading_control). Ignored by linear standalone.',
    )
    parser.add_argument('--tag', default=None, help='Suffix for Inputs_<tag>.csv and fig filenames.')
    parser.add_argument(
        '--gui',
        action='store_true',
        help='Open a desktop window to pick heading mode and MPC type, then run (requires tkinter / display).',
    )
    parser.add_argument('--no-show', action='store_true', help='Skip plt.show() (for batch runs).')
    parser.add_argument(
        '--mpc-nonlinear',
        action='store_true',
        help='Use a full-state nonlinear MPC tracker (CasADi) instead of the linear-from-YAML MPC tracker.',
    )
    parser.add_argument(
        '--t-end',
        type=float,
        default=None,
        metavar='SEC',
        help='Override scenario duration in seconds (default from script). Useful for fast tuning runs.',
    )
    parser.add_argument(
        '--rudder-smooth-alpha',
        type=float,
        default=None,
        metavar='A',
        help='Override YAML: low-pass rudder before nonlinear plant, u_filt = A*u_prev + (1-A)*u_cmd, A in [0,1]. '
        'Larger A => smoother (slower) rudder. Omit to use simulator.nonlinear_command_smooth_alpha_rudder from YAML.',
    )
    parser.add_argument(
        '--sail-smooth-alpha',
        type=float,
        default=None,
        metavar='A',
        help='Override YAML: low-pass sail before nonlinear plant (same filter as rudder). '
        'Omit to use simulator.nonlinear_command_smooth_alpha_sail from YAML.',
    )
    parser.add_argument(
        '--try-all',
        action='store_true',
        help='Run full nonlinear simulation twice: Riccati then MRAC (simulation.solve only).',
    )
    parser.add_argument(
        '--compare-three',
        action='store_true',
        help='Run all three: Riccati nonlinear, MRAC nonlinear, linear run_linear (MPC from YAML), then save overlay comparison plot.',
    )
    parser.add_argument(
        '--path-id',
        type=int,
        default=None,
        metavar='ID',
        help='Trajectory preset (5 = diamond). Default: env SAILBOAT_PATH_ID or 1. '
        'Regenerates the global reference before the scenario when set with --traj-points.',
    )
    parser.add_argument(
        '--traj-points',
        type=int,
        default=None,
        metavar='N',
        help='Number of reference waypoints (arc-length sampling). Default: env SAILBOAT_TRAJ_POINTS or 10000. '
        'Regenerates global_traj when set (optionally with --path-id).',
    )
    args = parser.parse_args()
    if args.gui and (args.compare_three or args.try_all):
        parser.error('--gui cannot be used with --compare-three or --try-all')
    if args.gui:
        picked = _gui_pick_controller(
            heading=args.heading,
            mpc_nonlinear=args.mpc_nonlinear,
            tag=args.tag,
            t_end=args.t_end,
            no_show=args.no_show,
            rudder_smooth_alpha=args.rudder_smooth_alpha,
            sail_smooth_alpha=args.sail_smooth_alpha,
        )
        if picked is None:
            return
        if picked.get('rudder_smooth_alpha') is not None:
            if not (0.0 <= float(picked['rudder_smooth_alpha']) <= 1.0):
                parser.error('--rudder-smooth-alpha must be in [0, 1]')
        if picked.get('sail_smooth_alpha') is not None:
            if not (0.0 <= float(picked['sail_smooth_alpha']) <= 1.0):
                parser.error('--sail-smooth-alpha must be in [0, 1]')
        scenario_1(
            save=True,
            heading_control=picked['heading_control'],
            output_tag=picked['output_tag'],
            rudder_smooth_alpha=picked['rudder_smooth_alpha'],
            sail_smooth_alpha=picked['sail_smooth_alpha'],
            mpc_nonlinear=picked['mpc_nonlinear'],
            t_end=picked['t_end'],
        )
        if not picked['no_show']:
            plt.show()
        return
    if args.compare_three:
        run_three_controllers_and_compare()
        if not args.no_show:
            plt.show()
        return
    if args.try_all:
        run_all_heading_trials()
        return
    global global_traj
    if args.path_id is not None or args.traj_points is not None:
        _kw = {}
        if args.path_id is not None:
            _kw['path_selected'] = args.path_id
        if args.traj_points is not None:
            _kw['N'] = args.traj_points
        global_traj, _, _ = generate_global_trajectory(**_kw)
        print(
            'Regenerated global_traj: path_id=%s, N=%d'
            % (
                args.path_id if args.path_id is not None else os.environ.get('SAILBOAT_PATH_ID', '1'),
                len(global_traj),
            )
        )
    save = True
    if args.rudder_smooth_alpha is not None and not (0.0 <= float(args.rudder_smooth_alpha) <= 1.0):
        parser.error('--rudder-smooth-alpha must be in [0, 1]')
    if args.sail_smooth_alpha is not None and not (0.0 <= float(args.sail_smooth_alpha) <= 1.0):
        parser.error('--sail-smooth-alpha must be in [0, 1]')
    scenario_1(
        save=save,
        heading_control=args.heading,
        output_tag=args.tag,
        rudder_smooth_alpha=args.rudder_smooth_alpha,
        sail_smooth_alpha=args.sail_smooth_alpha,
        mpc_nonlinear=args.mpc_nonlinear,
        t_end=args.t_end,
    )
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
    integrator = ode(fun).set_integrator('dopri5')    
    integrator.set_initial_value(x0, 0)
    # init heading controller
    controller = heading_controller(sampletime, max_rudder_angle=85*pi/180)
    controller.calculate_controller_params(YAW_TIMECONSTANT)
    
    return integrator, controller


class TimeOnlyIntegrator:
    """
    Advances ``t`` only; state is updated outside (for ``linear_standalone`` Euler steps).
    Compatible with ``simulate``'s use of ``integrator.t`` and ``integrator.integrate``.
    """

    def __init__(self, x0):
        self._y = np.asarray(x0, dtype=float).copy()
        self.t = 0.0

    def set_initial_value(self, x0, t0):
        self._y = np.asarray(x0, dtype=float).copy()
        self.t = float(t0)

    @property
    def y(self):
        return self._y

    @y.setter
    def y(self, val):
        self._y = np.asarray(val, dtype=float).copy()

    def integrate(self, end_time):
        self.t = float(end_time)

def scenario_1(
    save=False,
    heading_control=None,
    output_tag=None,
    rudder_smooth_alpha=None,
    sail_smooth_alpha=None,
    mpc_nonlinear: bool = False,
    t_end: float | None = None,
):
    n_states = 12
    if actor_dynamics:
        n_states = 14

    _tag = output_tag
    if _tag is None:
        _tag = os.environ.get('SAILBOAT_RUN_TAG', '').strip()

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


    

    waves_cfg = {}
    use_jonswap_wave = False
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
            use_jonswap_wave = True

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
    if t_end is None:
        t_end = 100.0
    else:
        t_end = float(t_end)
    print("Wind:Direction", wind.direction)
    #t_end = 57.
    sampletime = .1
    sail_sampletime = 0.5
    N_steps = int(t_end / sampletime)

    def set_predefined_sail_angle():
        predefined_sail_angle = ones(N_steps + 1)
        predefined_sail_angle[: int(30 / sampletime)] = 48 * pi / 180
        predefined_sail_angle[int(30 / sampletime) :] = 33 * pi / 180
        predefined_sail_angle[int(30 / sampletime) : int(50 / sampletime)] = 48 * pi / 180
        predefined_sail_angle[int(48 / sampletime) : int(55 / sampletime)] = 41 * pi / 180
        return predefined_sail_angle

    def set_predefined_sail_angle2():
        predefined_sail_angle = ones(N_steps + 1)
        predefined_sail_angle[: int(30 / sampletime)] = 48 * pi / 180
        predefined_sail_angle[int(30 / sampletime) : int(50 / sampletime)] = 48 * pi / 180
        predefined_sail_angle[int(58 / sampletime) :] = 41 * pi / 180
        return predefined_sail_angle

    sail_angle = set_predefined_sail_angle2()

    # MPC matrices use cfg.dt; must match sampletime for YAML LTI plant (x_{k+1}=A_d x_k+B_d u_k)
    mpc_tracker_nonlinear = None
    if mpc_nonlinear:
        from mpc_nonlinear_tracker import NonlinearMPCConfig, NonlinearMPCTracker

        nl_cfg = NonlinearMPCConfig()
        # keep dt consistent with the sim loop by default
        nl_cfg.dt = float(sampletime)
        mpc_tracker_nonlinear = NonlinearMPCTracker(nl_cfg)
        print('Using nonlinear MPC tracker (CasADi) for trajectory tracking.')
    else:
        # Linear MPC (from YAML LTI model) tracking the nonlinear plant.
        # Use weights that prioritize reducing position error; the defaults in
        # ``mpc_linear_from_yaml`` can otherwise prefer near-zero velocities at start.
        mpc_cfg = mpc_yaml.LinearMPCConfig(
            horizon=50,
            dt=sampletime,
            Q_pos=2000.0,
            Q_yaw=5.0,
            Q_vel=1.0,
            R_control=1.0,
        )
        mpc_tracker_nonlinear = mpc_yaml.LinearMPCFromYAML(mpc_cfg)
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
    
    _hc = heading_control
    if _hc is None:
        _hc = os.environ.get('SAILBOAT_HEADING_CONTROL', '').strip().lower()
    if not _hc:
        try:
            _hc = str(param_dict['simulator'].get('heading_control', 'riccati')).lower()
        except Exception:
            _hc = 'riccati'
    print('Heading control:', _hc)
    nonlinear_pid_sail = None
    nonlinear_sail_ref_vx = None
    nonlinear_smc_sail = None
    predefined_sail_for_sim = sail_angle
    if _hc == 'mrac':
        from mrac_heading_controller import MRACHeadingController

        controller2 = MRACHeadingController(sampletime)
        controller2.calculate_controller_params(YAW_TIMECONSTANT)
    elif _hc == 'smc':
        from linear_pid_controller import LinearSailPI, SailRefVxMatchWind
        from smc_yaw_controller import YawSMC

        controller2 = YawSMC(sampletime)
        nonlinear_smc_sail = None
        mpc_tracker_nonlinear = None
        # Outer ref: Vx → true wind speed with e = Vx - wind_speed; inner: PI on sail angle error.
        nonlinear_sail_ref_vx = SailRefVxMatchWind(sampletime, speed_error='vx_minus_wind')
        nonlinear_pid_sail = LinearSailPI(sampletime)
        predefined_sail_for_sim = None
    else:
        controller2 = heading_controller(sampletime)
        controller2.calculate_controller_params(YAW_TIMECONSTANT, Q=diag([1E-1, 100, 25]) * 0.001, r=ones((1, 1)) * 1000)

    gust_gen = None
    try:
        gusts_cfg = param_dict['simulator']['initial'].get('gusts', {})
    except Exception:
        gusts_cfg = {}
    if GustGenerator is not None and gusts_cfg.get('enabled', False):
        gust_gen = GustGenerator(tau=gusts_cfg.get('tau', 5.0), sigma=gusts_cfg.get('sigma', 1.0), seed=gusts_cfg.get('seed', None))
    else:
        gust_gen = None

    reset_interval = gusts_cfg.get('reset_interval', 20.0) if isinstance(gusts_cfg, dict) else 20.0

    if rudder_smooth_alpha is not None:
        rudder_cmd_smooth_alpha = float(rudder_smooth_alpha)
        if not (0.0 <= rudder_cmd_smooth_alpha <= 1.0):
            rudder_cmd_smooth_alpha = 0.15
    else:
        try:
            _rud_s = param_dict.get('simulator', {}).get('nonlinear_command_smooth_alpha_rudder', 0.15)
            rudder_cmd_smooth_alpha = float(_rud_s)
            if not (0.0 <= rudder_cmd_smooth_alpha <= 1.0):
                rudder_cmd_smooth_alpha = 0.15
        except (TypeError, ValueError):
            rudder_cmd_smooth_alpha = 0.15
    print('Nonlinear rudder command smooth alpha:', rudder_cmd_smooth_alpha)

    if sail_smooth_alpha is not None:
        sail_cmd_smooth_alpha = float(sail_smooth_alpha)
        if not (0.0 <= sail_cmd_smooth_alpha <= 1.0):
            sail_cmd_smooth_alpha = 0.15
    else:
        try:
            _sail_s = param_dict.get('simulator', {}).get('nonlinear_command_smooth_alpha_sail', 0.15)
            sail_cmd_smooth_alpha = float(_sail_s)
            if not (0.0 <= sail_cmd_smooth_alpha <= 1.0):
                sail_cmd_smooth_alpha = 0.15
        except (TypeError, ValueError):
            sail_cmd_smooth_alpha = 0.15
    print('Nonlinear sail command smooth alpha:', sail_cmd_smooth_alpha)

    rudder_cmd_pre = np.zeros(N_steps + 1)
    sail_cmd_pre = np.zeros(N_steps + 1)

    # Full nonlinear simulation (dopri5 + simulation.solve)
    x, t, separation, keel, sail_force, sail, r, obstacle_pos, _coupled_lin = simulate(
        N_steps, x, t, r, sail, environment, controller2,
        integrator, sampletime, sail_sampletime, global_traj, wind, predefined_sail_for_sim,
        gust_gen, reset_interval, sim_obstacles, mpc_tracker_nonlinear, ref_heading,
        linear_relinearize_period=None,
        command_smooth_alpha_rudder=rudder_cmd_smooth_alpha,
        command_smooth_alpha_sail=sail_cmd_smooth_alpha,
        rudder_cmd_pre_smooth=rudder_cmd_pre,
        sail_cmd_pre_smooth=sail_cmd_pre,
        nonlinear_pid_sail=nonlinear_pid_sail,
        nonlinear_sail_reference_vx=nonlinear_sail_ref_vx,
        nonlinear_smc_sail=nonlinear_smc_sail,
        mpc_sail_only=False,
    )
    print("Nonlinear simulation done.")

    _inputs_csv = 'Inputs.csv' if not _tag else 'Inputs_%s.csv' % _tag
    with open(_inputs_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Time', 'X Position', 'Y Position', 'Heading', 'Rudder Angle', 'Sail Angle'])
        for i in range(N_steps + 1):
            writer.writerow([t[i], x[POS_X, i], x[POS_Y, i], x[YAW, i], r[i], sail[i]])

    _plot_append = append + ('_' + _tag if _tag else '')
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
        append=_plot_append,
        obstacle_positions=obstacle_pos,
        global_trajectory=global_traj,
        water_current=environment[WATER_CURRENT],
        x_linear=None,
        rudder_cmd_pre_smooth=rudder_cmd_pre,
        sail_cmd_pre_smooth=sail_cmd_pre,
    )


    
    

def plots_maneuvers(t, x, r, sail, ref_heading, save, sail_force=None, keel_force=None, separation=None, wind=None, append="",obstacle_positions= None,global_trajectory=None, water_current=None, x_linear=None, rudder_cmd_pre_smooth=None, sail_cmd_pre_smooth=None):
    # plots
    if save:
        os.makedirs('figs', exist_ok=True)    
    speeds = [x[VEL_X, :], x[VEL_Y, :], x[VEL_Z, :]]
    speed_axlabels = ['Time / s', 'Speed / m/s']
    speed_labels = ['Forward', 'Leeway', 'Vertical']
    
    fig_speed, ax_speed = plot_time_fig(time=t, data=speeds, labels=speed_labels, ax_labels=speed_axlabels)
    
    angles = [x[ROLL, :], x[PITCH, :]]#, x[YAW, :]]
    angles_labels = ['Roll', 'Pitch']#, 'Heading']
    axlabels = ['Time / s', 'Angles / degree']
    scale = 180/pi
    
    fig_ang, ax_ang = plot_time_fig(time=t, data=angles, labels=angles_labels, ax_labels=axlabels, scale=scale)
    
    
    # Plot actual path (red solid) and reference trajectory (blue dashed)
    fig_traj, ax_traj = plot_series(
        x[POS_X, :],
        x[POS_Y, :],
        xlabel='$x_g$ / m',
        ylabel='$y_g$ / m',
        label='Actual Path',
        legend=False,
        color='red',
        linewidth=2,
        zorder=5,
    )
    actual_path_line = ax_traj.lines[-1]  # last line is actual path
    plot_arrows(x[POS_X, :], x[POS_Y, :], x[YAW, :], fig=fig_traj, ax=ax_traj, color='red')
    start_marker, = ax_traj.plot(x[POS_X, 0], x[POS_Y, 0], marker='x', color='b', markersize=10, linestyle='None', label='Start')

    # Reference trajectory (global, blue dashed)
    x_traj = np.zeros(len(global_trajectory))
    y_traj = np.zeros(len(global_trajectory))
    for i in range(len(global_trajectory)):
        x_traj[i] = global_trajectory[i][0]
        y_traj[i] = global_trajectory[i][1]
    ref_traj_line, = ax_traj.plot(
        x_traj, y_traj, color='blue', linestyle='--', lw=2, label='Reference Trajectory', zorder=2
    )

    # Linear system path (orange dashed). ``x_linear`` is full state (14), same indices as ``simulation``.
    if x_linear is not None:
        linear_path_line, = ax_traj.plot(
            x_linear[POS_X, :], x_linear[POS_Y, :], color='orange', linestyle='--', lw=2,
            label='Linear plant (standalone)',
        )
        plot_arrows(
            x_linear[POS_X, :], x_linear[POS_Y, :], x_linear[YAW, :],
            fig=fig_traj, ax=ax_traj, color='orange',
        )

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

    # When actual motion is tiny vs. reference scale (common for YAML LTI), the red track is
    # invisible on the main axes — add a zoom inset so the realized path is visible.
    try:
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes

        px_a = np.asarray(x[POS_X, :], dtype=float)
        py_a = np.asarray(x[POS_Y, :], dtype=float)
        span_act = float(max(np.ptp(px_a), np.ptp(py_a)))
        span_ref = float(max(np.ptp(x_traj), np.ptp(y_traj)))
        if span_act > 1e-12 and span_ref > 1e-12 and span_act < 0.05 * span_ref:
            axins = inset_axes(ax_traj, width='38%', height='38%', loc='lower left', borderpad=1.2)
            axins.plot(px_a, py_a, color='red', linewidth=2, label='Actual')
            axins.plot(x_traj, y_traj, color='blue', linestyle='--', linewidth=1, alpha=0.8)
            pad = max(0.2 * span_act, 1e-4)
            axins.set_xlim(float(np.min(px_a)) - pad, float(np.max(px_a)) + pad)
            axins.set_ylim(float(np.min(py_a)) - pad, float(np.max(py_a)) + pad)
            axins.set_aspect('equal', adjustable='datalim')
            axins.grid(True, alpha=0.3)
            axins.tick_params(labelsize=7)
            axins.set_title('Actual path (zoom)', fontsize=9)
    except Exception:
        pass

    # Do not replot global_trajectory here: it duplicates the blue reference and was drawn in
    # green *after* the red actual path, hiding the actual track whenever it overlaps the path.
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

    # heading plot (actual heading in red; reference / drift use default cycle)
    heading_data = [x[YAW, :] + 2*pi, ref_heading, arctan2(x[VEL_Y, :], x[VEL_X, :])]
    heading_labels = ['Heading', 'Reference', 'Drift']
    fig_heading, ax_heading = plot_time_fig(time=t, data=heading_data, labels=heading_labels, ax_labels=axlabels, scale=scale, ticks='ang')
    _hl = ax_heading.get_lines()
    if len(_hl) >= 1:
        _hl[0].set_color('red')
    
    # Calculate trajectory tracking error (distance from reference trajectory)
    tracking_error = np.zeros(len(t))
    for i in range(len(t)):
        # Find closest point on reference trajectory
        distances = np.sqrt((x_traj - x[POS_X, i])**2 + (y_traj - x[POS_Y, i])**2)
        tracking_error[i] = np.min(distances)
    
    # Trajectory tracking error plot
    fig_error, ax_error = plot_series(t, tracking_error, xlabel='Time / s', ylabel='Tracking Error / m', label='Distance from Reference')
    ax_error.legend()
    
    # Comparison plot: Nonlinear vs Linear System
    if x_linear is not None:
        fig_comparison, ((ax_pos, ax_head), (ax_velx, ax_vely)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Position comparison
        ax_pos.plot(t, x[POS_X, :], 'b-', linewidth=2, label='Nonlinear X')
        ax_pos.plot(t, x[POS_Y, :], 'b--', linewidth=2, label='Nonlinear Y')
        ax_pos.plot(t, x_linear[POS_X, :], 'r-', linewidth=2, label='Linear X')
        ax_pos.plot(t, x_linear[POS_Y, :], 'r--', linewidth=2, label='Linear Y')
        ax_pos.set_xlabel('Time [s]')
        ax_pos.set_ylabel('Position [m]')
        ax_pos.set_title('Position Comparison: Nonlinear vs Linear')
        ax_pos.legend()
        ax_pos.grid(True, alpha=0.3)
        
        # Heading comparison
        ax_head.plot(t, np.rad2deg(x[YAW, :]), 'b-', linewidth=2, label='Nonlinear Heading')
        ax_head.plot(t, np.rad2deg(x_linear[YAW, :]), 'r-', linewidth=2, label='Linear Heading')
        ax_head.set_xlabel('Time [s]')
        ax_head.set_ylabel('Heading [deg]')
        ax_head.set_title('Heading Comparison: Nonlinear vs Linear')
        ax_head.legend()
        ax_head.grid(True, alpha=0.3)
        
        # Velocity X comparison
        ax_velx.plot(t, x[VEL_X, :], 'b-', linewidth=2, label='Nonlinear Vx')
        ax_velx.plot(t, x_linear[VEL_X, :], 'r-', linewidth=2, label='Linear Vx')
        ax_velx.set_xlabel('Time [s]')
        ax_velx.set_ylabel('Velocity X [m/s]')
        ax_velx.set_title('Forward Velocity Comparison')
        ax_velx.legend()
        ax_velx.grid(True, alpha=0.3)
        
        # Velocity Y comparison
        ax_vely.plot(t, x[VEL_Y, :], 'b-', linewidth=2, label='Nonlinear Vy')
        ax_vely.plot(t, x_linear[VEL_Y, :], 'r-', linewidth=2, label='Linear Vy')
        ax_vely.set_xlabel('Time [s]')
        ax_vely.set_ylabel('Velocity Y [m/s]')
        ax_vely.set_title('Leeway Velocity Comparison')
        ax_vely.legend()
        ax_vely.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save:
            fig_comparison.savefig(f'figs/system_comparison{append}.png', dpi=150, bbox_inches='tight')
        else:
            plt.show(block=False)
    
    # Rudder / sail: ``r`` and ``sail`` are applied (post low-pass) commands; optional pre-smooth series for overlay.
    rudder_deg = r * 180 / pi
    rud_lbl = 'Rudder (applied to plant)' if rudder_cmd_pre_smooth is not None else 'Rudder Command'
    fig_rudder, ax_rudder = plot_series(t, rudder_deg, xlabel='Time / s', ylabel='Rudder Angle / degree', label=rud_lbl)
    if rudder_cmd_pre_smooth is not None:
        ax_rudder.plot(
            t,
            np.asarray(rudder_cmd_pre_smooth, dtype=float) * 180 / pi,
            '--',
            linewidth=1.5,
            alpha=0.85,
            label='Rudder (pre-smooth)',
        )
    ax_rudder.legend()

    sail_deg = sail * 180 / pi
    sail_lbl = 'Sail (applied to plant)' if sail_cmd_pre_smooth is not None else 'Sail Command'
    fig_sail, ax_sail = plot_series(t, sail_deg, xlabel='Time / s', ylabel='Sail Angle / degree', label=sail_lbl)
    if sail_cmd_pre_smooth is not None:
        ax_sail.plot(
            t,
            np.asarray(sail_cmd_pre_smooth, dtype=float) * 180 / pi,
            '--',
            linewidth=1.5,
            alpha=0.85,
            label='Sail (pre-smooth)',
        )
    ax_sail.legend()

    if '_mrac' in append.lower():
        ax_traj.set_title('Ground track — MRAC adaptive heading')
        ax_speed.set_title('Speeds — MRAC')
        ax_ang.set_title('Roll / pitch — MRAC')
        ax_heading.set_title('Heading — MRAC')
        ax_rudder.set_title('Rudder — MRAC')
        ax_sail.set_title('Sail — MRAC')
        ax_error.set_title('Tracking error — MRAC')

    def _save_eps_png(fig, stem):
        fig.savefig('figs/%s%s.eps' % (stem, append))
        fig.savefig('figs/%s%s.png' % (stem, append), dpi=150, bbox_inches='tight')

    if save:
        _save_eps_png(fig_heading, 'heading')
        _save_eps_png(fig_ang, 'angles')
        _save_eps_png(fig_speed, 'speeds')
        _save_eps_png(fig_traj, 'trajectories')
        _save_eps_png(fig_error, 'tracking_error')
        _save_eps_png(fig_rudder, 'rudder_command')
        _save_eps_png(fig_sail, 'sail_command')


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
    
    x, t, separation, keel, sail_force, sail, r, obstacle_pos, _x_lin = simulate(N_steps, x, t, r, sail, environment, 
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
    
def simulate(N_steps, x, t, r, sail, environment, controller, integrator, sampletime, sail_sampletime, trajectory, wind=None, predefined_sail_angle=None, gust_gen=None, reset_interval=None, sim_obstacles=False, mpc_tracker=None, ref_heading_arr=None, linear_relinearize_period=None, linear_standalone=False, linear_control='mpc', pid_heading=None, pid_sail=None, linear_plant='hybrid', command_smooth_alpha=None, command_smooth_alpha_rudder=None, command_smooth_alpha_sail=None, rudder_cmd_pre_smooth=None, sail_cmd_pre_smooth=None, sail_reference_vx_wind=None, linear_wave_disp_scale=None, nonlinear_pid_sail=None, nonlinear_sail_reference_vx=None, nonlinear_smc_sail=None, mpc_sail_only=False):
    """
    If ``linear_relinearize_period`` is set, integrates a coupled ``x_linear`` alongside
    the nonlinear integrator (see module docs in ``linearize_systems``).

    If ``linear_standalone`` is True, the state ``x`` is advanced either by:

    * ``linear_plant='hybrid'`` (default): Euler on ``solve_partial_linear`` (partially
      linearized hull/sail/rudder); anchor at the previous linear state and previous-step refs.
    * ``linear_plant='yaml_lti'``: matrix LTI from ``yaml_lti_sim`` (forces from actuator
      angles; commands drive actuators only). Use ``sampletime`` as the discrete step.

    Use ``linear_control='mpc'`` (default) with a separate ``mpc_tracker``, or
    ``linear_control='pid'`` with ``pid_heading`` (``LinearHeadingPID``); PID ignores MPC.
    Optional ``pid_sail`` (``LinearSailPI``): PI loop on sail angle tracking a reference—either
    ``predefined_sail_angle[i]`` when provided, else wind-based ``sail_angle(...)``.
    Incompatible with ``linear_relinearize_period``.

    ``command_smooth_alpha`` (``None`` or ``[0, 1]``): shared low-pass weight for **both** rudder and
    sail when the per-axis values below are ``None``. ``None`` keeps legacy defaults (0.1 except PID
    linear standalone → 0 for both).

    ``command_smooth_alpha_rudder`` / ``command_smooth_alpha_sail`` (``None`` or ``[0, 1]``): optional
    per-actuator overrides. Each uses ``command_smooth_alpha`` as fallback when ``None``, then the
    same legacy default as above.

    ``rudder_cmd_pre_smooth`` / ``sail_cmd_pre_smooth``: optional length-``N_steps+1`` float arrays
    filled in-place each step with the controller command **before** that low-pass (for plotting
    vs. ``r`` / ``sail``, which store the command **applied** to the plant / environment).

    ``sail_reference_vx_wind``: optional object with ``reference_sail_angle(wind_speed, vel_x_body)``
    (e.g. ``linear_pid_controller.SailRefVxMatchWind``). When set on the linear PID path, its output
    is used as ``ref_sail`` instead of ``predefined_sail_angle`` / wind ``sail_angle``.

    ``linear_wave_disp_scale`` (``None`` or float, default ``None`` → ``0``): for ``linear_plant='yaml_lti'``
    only, if ``> 0`` and ``environment[WAVE]`` has ``surface(x,y,t)``, apply kinematic displacement
    (heave = elevation; horizontal position += scale * surface gradients). Nonlinear runs use wave forces
    instead.

    ``nonlinear_pid_sail`` / ``nonlinear_sail_reference_vx``: when both are set and
    ``linear_standalone`` is False, use ``LinearSailPI`` + an object with
    ``reference_sail_angle(wind_speed, vel_x_body)`` (e.g. ``SailRefVxMatchWind``) each step for the
    full nonlinear plant. Use ``predefined_sail_angle=None`` so applied sail comes from this command
    (not a time table).

    For full nonlinear runs, ``scenario_1`` passes ``command_smooth_alpha_rudder`` and
    ``command_smooth_alpha_sail`` from YAML (``nonlinear_command_smooth_alpha_rudder`` /
    ``nonlinear_command_smooth_alpha_sail``) so rudder and sail commands are low-pass filtered before
    the plant. CLI overrides: ``--rudder-smooth-alpha``, ``--sail-smooth-alpha``.

    Full nonlinear + ``mpc_tracker``: when the MPC solve succeeds, both rudder and sail from MPC are
    used; a nonempty ``predefined_sail_angle`` table does **not** override sail in that case (if the
    solver fails, the table is used again when provided).

    ``mpc_sail_only`` (default ``False``): if ``True``, a successful MPC solve updates **sail** only;
    rudder stays from ``controller.control``.

    ``nonlinear_smc_sail`` (optional ``SailSMC``): if set without ``nonlinear_pid_sail``, sail uses
    sliding-mode tracking of ``nonlinear_sail_reference_vx`` / ``sail_angle(...)`` ref. ``scenario_1``
    ``smc`` uses ``LinearSailPI`` + ``SailRefVxMatchWind`` instead (PID on sail angle, ref from
    ``e = Vx - wind_speed`` vs true wind speed).

    Reference heading for rudder / heading error (and ``ref_heading_arr``): bearing from the boat
    to the **closest** waypoint in x,y on ``trajectory`` (Euclidean; ``nearest_waypoint`` with
    no visited filter). MPC uses the same index as the start of its horizon along the polyline.

    """
    t1 = perf_counter()
    last_reset_time = 0.0

    # Prepare obstacle tracking once before the main loop (allocate arrays, record initial positions)
    obstacle_positions = None
    obs_list = None
    # command smoothing (low-pass) to reduce oscillations
    last_applied_rudder = environment[RUDDER_ANGLE]
    last_applied_sail = environment[SAIL_ANGLE]
    mpc_sail_only = bool(mpc_sail_only)

    def _resolve_cmd_smooth_alpha(specific, shared):
        if specific is not None:
            v = float(specific)
            if v < 0.0 or v > 1.0:
                raise ValueError('command smooth alpha must be in [0, 1]')
            return v
        if shared is not None:
            v = float(shared)
            if v < 0.0 or v > 1.0:
                raise ValueError('command_smooth_alpha must be in [0, 1]')
            return v
        v = 0.1  # larger => more weight on u_prev (stronger low-pass)
        if linear_standalone and str(linear_control).lower() == 'pid':
            v = 0.0
        return v

    cmd_smooth_alpha_rudder = _resolve_cmd_smooth_alpha(command_smooth_alpha_rudder, command_smooth_alpha)
    cmd_smooth_alpha_sail = _resolve_cmd_smooth_alpha(command_smooth_alpha_sail, command_smooth_alpha)

    if linear_standalone and linear_relinearize_period is not None:
        raise ValueError("linear_standalone and linear_relinearize_period are mutually exclusive")
    lp = str(linear_plant).lower()
    if lp == 'yaml_lti' and not linear_standalone:
        raise ValueError("linear_plant 'yaml_lti' requires linear_standalone=True")
    if linear_standalone:
        if lp not in ('hybrid', 'yaml_lti'):
            raise ValueError("linear_plant must be 'hybrid' or 'yaml_lti'")
        lc = str(linear_control).lower()
        if lc not in ('mpc', 'pid'):
            raise ValueError("linear_control must be 'mpc' or 'pid'")
        if lc == 'mpc' and mpc_tracker is None:
            raise ValueError("linear_control='mpc' requires a non-None mpc_tracker (e.g. LinearMPCFromYAML).")
        if lc == 'pid' and pid_heading is None:
            from linear_pid_controller import LinearHeadingPID
            pid_heading = LinearHeadingPID(sampletime)

    n_lin = x.shape[0]
    if linear_standalone and (n_lin != 14 or not actor_dynamics):
        raise ValueError("linear_standalone requires 14 states and simulation.actor_dynamics")
    use_linear_coupled = (
        not linear_standalone
        and linear_relinearize_period is not None
        and float(linear_relinearize_period) > 0
        and n_lin == 14
        and actor_dynamics
    )
    if use_linear_coupled:
        x_linear = np.zeros((n_lin, N_steps + 1))
        x_linear[:, 0] = np.asarray(x[:, 0], dtype=float)
        x_eq = np.asarray(x[:, 0], dtype=float).copy()
        u_eq = np.array(
            [float(environment[RUDDER_ANGLE]), float(environment[SAIL_ANGLE])],
            dtype=float,
        )
        t_next_relin = float(linear_relinearize_period)
    else:
        x_linear = None

    if linear_standalone and lp == 'hybrid':
        u_prev_linear = np.array(
            [float(environment[RUDDER_ANGLE]), float(environment[SAIL_ANGLE])],
            dtype=float,
        )
    else:
        u_prev_linear = None

    A_d_lt = B_d_lt = None
    if linear_standalone and lp == 'yaml_lti':
        A_d_lt, B_d_lt = build_discrete_linear_sailboat_model(float(sampletime))

    if linear_wave_disp_scale is None:
        linear_wave_disp_scale_f = 0.0
    else:
        try:
            linear_wave_disp_scale_f = float(linear_wave_disp_scale)
        except (TypeError, ValueError):
            linear_wave_disp_scale_f = 0.0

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
        mpc_command_ok = False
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
        n_tr = int(trajectory.shape[0])

        # Closest waypoint on the polyline (no visited set): same anchor for rudder ref and MPC horizon.
        if n_tr > 0:
            waypoints_tuples = [(float(pt[0]), float(pt[1])) for pt in trajectory[:, :2]]
            idx, wp_tuple = nearest_waypoint(
                [float(x[POS_X, i]), float(x[POS_Y, i])], waypoints_tuples, visited=None
            )
            i_nearest = int(idx) % n_tr
            mpc_ref_start_idx = i_nearest
            ref_x, ref_y = float(wp_tuple[0]), float(wp_tuple[1])
            # For Yaw SMC, use a look-ahead point along the path polyline.
            if controller.__class__.__name__ == 'YawSMC':
                ref_x, ref_y = lookahead_point_along_path(waypoints_tuples, i_nearest, lookahead_dist)
            dx = float(ref_x) - float(x[POS_X, i])
            dy = float(ref_y) - float(x[POS_Y, i])
            ref_head_glob = math.atan2(dy, dx)
        else:
            mpc_ref_start_idx = 0
            ref_head_glob = 0.0
        # record scalar reference heading for plotting / analysis
        if ref_heading_arr is not None:
            try:
                ref_heading_arr[i] = ref_head_glob
            except Exception:
                pass

        traj_np = trajectory

        if linear_standalone and str(linear_control).lower() == 'pid':
            current_wind = environment[TRUE_WIND] if environment[TRUE_WIND] is not None else wind
            apparent_wind = calculate_apparent_wind(
                x[YAW, i], x[VEL_X, i], x[VEL_Y, i], current_wind, x[ROLL, i]
            )
            rudder_cmd = pid_heading.rudder_command(
                ref_head_glob, x[YAW, i], x[YAW_RATE, i], speed, x[ROLL, i], drift_angle=drift
            )
            if sail_reference_vx_wind is not None:
                ref_sail = float(
                    sail_reference_vx_wind.reference_sail_angle(
                        float(current_wind.strength), float(x[VEL_X, i])
                    )
                )
            elif predefined_sail_angle is not None:
                ref_sail = float(predefined_sail_angle[i])
            else:
                ref_sail = float(sail_angle(apparent_wind.angle, apparent_wind.speed, SAIL_STRETCHING))
            if pid_sail is not None:
                sail_cmd = pid_sail.sail_command(ref_sail, float(x[SAIL_STATE, i]))
            else:
                sail_cmd = ref_sail
        else:
            set_ctx = getattr(controller, 'set_plant_context', None)
            if callable(set_ctx):
                set_ctx(x[:, i], environment, float(current_time))
            if not (linear_standalone and mpc_tracker is not None):
                rudder_cmd = controller.control(
                    ref_head_glob, x[YAW, i], x[YAW_RATE, i], speed, x[ROLL, i], drift_angle=drift
                )
            else:
                rudder_cmd = environment[RUDDER_ANGLE]
            sail_cmd = environment[SAIL_ANGLE]

            current_wind = environment[TRUE_WIND] if environment[TRUE_WIND] is not None else wind
            apparent_wind = calculate_apparent_wind(
                x[YAW, i], x[VEL_X, i], x[VEL_Y, i], current_wind, x[ROLL, i]
            )
            if (
                not linear_standalone
                and nonlinear_pid_sail is not None
                and nonlinear_sail_reference_vx is not None
            ):
                _ix = int(SAIL_STATE)
                _meas_sail = (
                    float(x[_ix, i]) if x.shape[0] > _ix else float(environment[SAIL_ANGLE])
                )
                _ref_s = float(
                    nonlinear_sail_reference_vx.reference_sail_angle(
                        float(current_wind.strength), float(x[VEL_X, i])
                    )
                )
                sail_cmd = nonlinear_pid_sail.sail_command(_ref_s, _meas_sail)
            elif not linear_standalone and nonlinear_smc_sail is not None:
                _ixs = int(SAIL_STATE)
                _meas_s = (
                    float(x[_ixs, i]) if x.shape[0] > _ixs else float(environment[SAIL_ANGLE])
                )
                if nonlinear_sail_reference_vx is not None:
                    _ref_sigma = float(
                        nonlinear_sail_reference_vx.reference_sail_angle(
                            float(current_wind.strength), float(x[VEL_X, i])
                        )
                    )
                else:
                    _ref_sigma = float(
                        sail_angle(apparent_wind.angle, apparent_wind.speed, SAIL_STRETCHING)
                    )
                sail_cmd = nonlinear_smc_sail.sail_command(_ref_sigma, _meas_s)
            mpc_yaw = None
            if mpc_tracker is not None:
                try:
                    rudder_cmd_mpc, sail_cmd_mpc, ok, mpc_yaw = mpc_tracker.solve(
                        traj_np, mpc_ref_start_idx, environment, current_time, True, x[:, i])
                    if ok:
                        if not mpc_sail_only:
                            rudder_cmd = rudder_cmd_mpc
                        if nonlinear_smc_sail is None:
                            sail_cmd = sail_cmd_mpc
                        mpc_command_ok = True
                except Exception:
                    pass

            if i % int(sail_sampletime / sampletime) == 0:
                direct_sail = sail_angle(apparent_wind.angle, apparent_wind.speed, SAIL_STRETCHING)
            else:
                direct_sail = sail_angle(apparent_wind.angle, apparent_wind.speed, SAIL_STRETCHING)
                # Do not overwrite MPC/linear-standalone / nonlinear MPC commands on substeps.
                if (
                    not (linear_standalone and mpc_tracker is not None)
                    and nonlinear_pid_sail is None
                    and mpc_tracker is None
                    and nonlinear_smc_sail is None
                ):
                    rudder_cmd = environment[RUDDER_ANGLE]
                    sail_cmd = environment[SAIL_ANGLE]

        if rudder_cmd_pre_smooth is not None:
            rudder_cmd_pre_smooth[i] = float(rudder_cmd)
        if sail_cmd_pre_smooth is not None:
            sail_cmd_pre_smooth[i] = float(sail_cmd)

        rudder_plant = rudder_cmd
        sail_plant = sail_cmd

        # Low-pass **before** linear plant integration so yaml_lti / hybrid see filtered commands.
        if linear_standalone and cmd_smooth_alpha_rudder > 1e-15:
            rudder_plant = float(
                cmd_smooth_alpha_rudder * last_applied_rudder
                + (1.0 - cmd_smooth_alpha_rudder) * float(rudder_plant)
            )
        if linear_standalone and cmd_smooth_alpha_sail > 1e-15:
            sail_plant = float(
                cmd_smooth_alpha_sail * last_applied_sail
                + (1.0 - cmd_smooth_alpha_sail) * float(sail_plant)
            )

        # Coupled path: refs as in environment before this step's command update (matches nonlinear ODE)
        if use_linear_coupled:
            u_refs_for_integrate = np.array(
                [float(environment[RUDDER_ANGLE]), float(environment[SAIL_ANGLE])],
                dtype=float,
            )
        elif linear_standalone:
            u_refs_for_integrate = np.array([float(rudder_plant), float(sail_plant)], dtype=float)

        if linear_standalone:
            t_step_end = float(i + 1) * sampletime
            if lp == 'yaml_lti':
                u_vec = np.asarray(u_refs_for_integrate, dtype=float).ravel()
                x8 = state14_to_state8(x[:, i])
                x8_next = A_d_lt @ x8 + B_d_lt @ u_vec
                x8_next = np.nan_to_num(np.asarray(x8_next, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
                # Body-frame VEL_X/VEL_Y must be rotated into global rates (same as simulation.solve).
                # The LTI A matrix uses px_dot=vx, py_dot=vy, which wrongly treats body speeds as global;
                # overwrite position rows. Use **post-update** body velocities x8_next[3:5] (not x8[3:5]):
                # at k=0, x8 velocities are zero but B_d@u may already produce nonzero x8_next[3:5]; using
                # start velocities would freeze px, py for the first step and under-integrate every step.
                psi = float(x8_next[2])
                vx_b = float(x8_next[3])
                vy_b = float(x8_next[4])
                dt_st = float(sampletime)
                x8_next[0] = float(x8[0]) + dt_st * (vx_b * math.cos(psi) - vy_b * math.sin(psi))
                x8_next[1] = float(x8[1]) + dt_st * (vy_b * math.cos(psi) + vx_b * math.sin(psi))
                x[:, i + 1] = np.asarray(x[:, i], dtype=float).copy()
                state8_to_state14_inplace(x8_next, x[:, i + 1])
                # Degrees of freedom not in the 8-state YAML model stay identically zero
                x[POS_Z, i + 1] = 0.0
                x[ROLL : PITCH + 1, i + 1] = 0.0
                x[VEL_Z, i + 1] = 0.0
                x[ROLL_RATE : PITCH_RATE + 1, i + 1] = 0.0
                x[VEL_X : VEL_Z + 1, i + 1] = np.clip(
                    x[VEL_X : VEL_Z + 1, i + 1], -200.0, 200.0
                )
                yw = float(x[YAW, i + 1])
                while yw > pi:
                    yw -= 2.0 * pi
                while yw < -pi:
                    yw += 2.0 * pi
                x[YAW, i + 1] = yw
                x[RUDDER_STATE : SAIL_STATE + 1, i + 1] = np.clip(
                    x[RUDDER_STATE : SAIL_STATE + 1, i + 1], -pi, pi
                )
                if linear_wave_disp_scale_f > 0.0:
                    from waves import apply_linear_wave_surface_displacement

                    apply_linear_wave_surface_displacement(
                        x[:, i + 1],
                        environment[WAVE],
                        t_step_end,
                        linear_wave_disp_scale_f,
                    )
            else:
                saved_rud = environment[RUDDER_ANGLE]
                saved_sail = environment[SAIL_ANGLE]
                environment[RUDDER_ANGLE] = float(u_refs_for_integrate[0])
                environment[SAIL_ANGLE] = float(u_refs_for_integrate[1])
                x_anchor = np.asarray(x[:, i - 1], dtype=float).copy() if i > 0 else np.asarray(x[:, 0], dtype=float).copy()
                fk = solve_partial_linear(t_step_end, x[:, i], x_anchor, u_prev_linear)
                fk = np.nan_to_num(np.asarray(fk, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
                u_prev_linear = u_refs_for_integrate.copy()
                environment[RUDDER_ANGLE] = saved_rud
                environment[SAIL_ANGLE] = saved_sail
                x[:, i + 1] = x[:, i] + sampletime * fk
                x[VEL_X : VEL_Z + 1, i + 1] = np.clip(
                    x[VEL_X : VEL_Z + 1, i + 1], -200.0, 200.0
                )
                x[ROLL : YAW + 1, i + 1] = np.clip(
                    x[ROLL : YAW + 1, i + 1], -4.0 * np.pi, 4.0 * np.pi
                )
            integrator.integrate(t_step_end)
            t[i + 1] = integrator.t
        else:
            integrator.integrate(integrator.t+sampletime)
            t[i+1] = integrator.t
            x[:, i+1] = integrator.y
        
        # Apply smoothing to commands before writing into environment (nonlinear plant: filter here;
        # linear_standalone: rudder_plant/sail_plant already filtered when per-axis alpha > 0).
        if linear_standalone:
            applied_rudder = float(rudder_plant)
            applied_sail = float(sail_plant)
        else:
            applied_rudder = cmd_smooth_alpha_rudder * last_applied_rudder + (
                1.0 - cmd_smooth_alpha_rudder
            ) * float(rudder_plant)
            # Time-table sail overrides ``sail_plant`` unless MPC (or no table) supplies the command.
            if predefined_sail_angle is not None and not mpc_command_ok:
                applied_sail = float(predefined_sail_angle[i])
            else:
                applied_sail = cmd_smooth_alpha_sail * last_applied_sail + (
                    1.0 - cmd_smooth_alpha_sail
                ) * float(sail_plant)

        # write into environment and history
        environment[RUDDER_ANGLE] = applied_rudder
        environment[SAIL_ANGLE] = applied_sail
        last_applied_rudder = applied_rudder
        last_applied_sail = applied_sail
        # Same as environment / plant input; see ``rudder_cmd_pre_smooth`` for pre-filter controller output.
        r[i] = float(applied_rudder)
        sail[i] = float(applied_sail)

        # Coupled partially-linear state: same wind/gust; refs for RHS match nonlinear ODE on this step.
        # On each relinearize boundary: snap x_linear <- x (nonlinear truth) so hybrid segments do not
        # drift unbounded with a frozen x_eq; between boundaries Euler-integrate the hybrid field.
        if use_linear_coupled:
            saved_rud = environment[RUDDER_ANGLE]
            saved_sail = environment[SAIL_ANGLE]
            environment[RUDDER_ANGLE] = float(u_refs_for_integrate[0])
            environment[SAIL_ANGLE] = float(u_refs_for_integrate[1])
            fk = solve_partial_linear(
                float(t[i + 1]), x_linear[:, i], x_eq, u_eq
            )
            environment[RUDDER_ANGLE] = saved_rud
            environment[SAIL_ANGLE] = saved_sail
            fk = np.nan_to_num(np.asarray(fk, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
            if t[i + 1] + 1e-9 >= t_next_relin:
                # Resync to full simulation; update trim for the next interval
                x_linear[:, i + 1] = np.asarray(x[:, i + 1], dtype=float)
                x_eq[:] = x_linear[:, i + 1]
                u_eq[0] = float(r[i])
                u_eq[1] = float(sail[i])
                t_next_relin += float(linear_relinearize_period)
            else:
                x_linear[:, i + 1] = x_linear[:, i] + sampletime * fk
                x_linear[VEL_X : VEL_Z + 1, i + 1] = np.clip(
                    x_linear[VEL_X : VEL_Z + 1, i + 1], -200.0, 200.0
                )
                x_linear[ROLL : YAW + 1, i + 1] = np.clip(
                    x_linear[ROLL : YAW + 1, i + 1], -4.0 * np.pi, 4.0 * np.pi
                )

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

    if rudder_cmd_pre_smooth is not None and N_steps > 0:
        rudder_cmd_pre_smooth[N_steps] = float(rudder_cmd_pre_smooth[N_steps - 1])
    if sail_cmd_pre_smooth is not None and N_steps > 0:
        sail_cmd_pre_smooth[N_steps] = float(sail_cmd_pre_smooth[N_steps - 1])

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
        
    return x, t, separation, keel, sail_force, sail, r, obstacle_positions, x_linear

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
    

    
def plot_series(x, y, fig=None, ax=None, N_subplot=1, n_subplot=1, title=None, xlabel=None, ylabel=None, label=None, legend=False, **plot_kw):
    if fig is None:
        fig = plt.figure()
    if ax is None:
        ax = fig.add_subplot(N_subplot, 1, n_subplot)
    ax.plot(x, y, label=label, **plot_kw)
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
