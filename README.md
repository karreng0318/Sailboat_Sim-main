## Sailboat Sim

Nonlinear sailboat simulator and controllers (MPC / MRAC / SMC / PID).

### Run

From the repo root:

```bash
PYTHONPATH=src venv/bin/python src/run.py
```

Optional:

- `--heading {riccati,mrac,smc}`: choose heading controller (full nonlinear ODE)
- `--compare-three`: compare nonlinear Riccati + MRAC + linear PID and plot overlays
- `--no-show`: skip `plt.show()` (batch runs)

### Reinforcement learning (path following)

Train a PPO policy (rudder + sail) on the nonlinear simulator:

```bash
# path-id 1 = default B-spline (presets 1–4, 7–12)
# 12 wind directions (0,30,...,330°), 300 s per episode
PYTHONPATH=src venv/bin/python src/train_rl.py \
  --save-dir rl_models_v4 --timesteps 800000 --episode-seconds 300 \
  --path-id 1 --n-envs 4
```

**How training runs:** Stable-Baselines3 **PPO** with 4 parallel `SailboatGymEnv` instances. Each `reset()` picks one of **12** wind headings and runs **300 s** (3000 steps at 0.1 s) on the **full** reference loop. Observations include true/apparent wind; actions are rudder + sail references into the nonlinear `simulation.solve()` ODE.

**Full-course eval** (one lap attempt per wind, no early abort off-track):

```bash
PYTHONPATH=src venv/bin/python src/eval_rl.py \
  --model rl_models_v4/best/best_model \
  --vecnorm rl_models_v4/vecnormalize.pkl \
  --plot-dir rl_models_v4/plots
```

Episode length is auto (~loop perimeter / speed). Default wind sweep = all 12 directions.

Other algorithms: `--algo sac`, `td3`, or `a2c`. Add `--waves` for JONSWAP-style wave config from YAML.

### Notes

- Outputs: `Inputs.csv` and figures under `figs/` (depending on run flags / config).
- RL checkpoints: `rl_models/` (TensorBoard logs in `rl_models/tb/`).

