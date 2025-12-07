## MPC Path Planner & Sailboat Dynamics — Technical Report

### 1. Purpose

This document describes the Model Predictive Control (MPC) path planner implemented in `src/mpc_path_planner.py` and summarizes how the cost function is constructed. It includes the state/control definitions, the simplified dynamics used by the MPC in the current integration, a term-by-term breakdown of the cost, constraints, solver configuration and practical implementation notes (including CasADi-specific issues encountered during integration).

### 2. High-level description

- The MPC computes a finite-horizon sequence of references (the code currently uses a heading reference variable per horizon step) that the lower-level heading controller converts into actuator commands (rudder/sail).
- The optimizer is constructed using CasADi's `Opti` API and solved with IPOPT.
- The MPC aims to track a look-ahead waypoint while respecting actuator limits and simple dynamic feasibility.

### 3. States and controls

The simulator uses a 14-element state vector (order used in the code):

- POS_X, POS_Y, POS_Z — position components
- ROLL, PITCH, YAW — orientation angles
- VEL_X, VEL_Y, VEL_Z — linear velocities
- ROLL_RATE, PITCH_RATE, YAW_RATE — angular rates
- RUDDER_ANGLE, SAIL_ANGLE — actuator states

Control decision variable in the MPC (per horizon step):

- U_k: desired heading reference (scalar per horizon step).

The Opti variables are assembled as:

- X ∈ R^{n_x × (N+1)} (stacked states across horizon)
- U ∈ R^{n_u × N} (stacked control/reference across horizon)


### 4. Dynamics used in the MPC

Two possibilities exist in the codebase:

1. Full nonlinear 14-state dynamics (heavy, depends on environment: wind/waves). This requires passing wind/wave/time as additional parameters to the CasADi function to avoid free-variable errors.
2. A simplified, kinematic/low-order dynamics model (self-contained) that depends only on the current state `x` and control `u`. This approach was used as a pragmatic integration strategy in the repository to avoid symbolic free-variable errors.

The simplified dynamics are a small-step discrete update of the form

$$x_{k+1} = x_k + \text{f\_kin}(x_k, u_k) \cdot \Delta t$$

where `f_kin` computes small increments for position, velocities and rates using simple, bounded algebraic functions (rudder produces yaw rate, damping on velocities/rates, first-order rudder dynamics). The exact coefficients are implementation-specific and intentionally conservative for numerical robustness.


### 5. Cost function — term-by-term

The total cost minimized by the optimizer is constructed as a sum over horizon steps (index k = 0..N-1). Using shorthand notation, the cost J is

$$J = \sum_{k=0}^{N-1} J_k$$

with per-step contributions:

1) Waypoint (position) tracking

$$J^{\\text{pos}}_k = W_{\\text{dev}} \\; \\| p_{k+1} - p_{\\text{ref}} \\|^2$$

where $p_{k+1} = [x_{k+1}, y_{k+1}]^T$ are the predicted positions at step $k+1$ and $p_{\\text{ref}}$ is the look-ahead waypoint (the planner uses `P_L[0:2]` in the code). The weight $W_{\\text{dev}}$ is set by `W_deviation_global`.

2) Heading tracking

The planner penalizes angular error between the boat heading and the desired heading reference $u_k$.

$$J^{\\text{yaw}}_k = W_{\\text{yaw}} \\; \\left(\\text{angle\\_diff}(\\psi_k, u_k)\\right)^2$$

`angle_diff` is a 2π-wrapped difference (implemented via a small helper that uses sin/cos arithmetic). Weight `W_heading_trackable` is used in code.

3) Actuator/Reference smoothness (penalize changes)

Smoothness penalties discourage abrupt changes in actuator states or the reference signal across successive horizon steps:

$$J^{\\text{smooth}}_k = W_{\\delta r} \\; (\\delta r_k)^2 + W_{\\delta s} \\; (\\delta s_k)^2 + W_{\\delta u} \\; \\| u_k - u_{k-1} \\|^2$$

where $\\delta r_k$ and $\\delta s_k$ are differences in rudder and sail angles between consecutive predicted steps (if available). In code these are `W_rudder_change` and `W_sail_change` plus a 1.0 factor on `U` difference.

4) Stall prevention

To avoid predicted speeds below a minimum, the planner penalizes the shortfall:

$$J^{\\text{stall}}_k = W_{\\text{stall}} \\; \\left(\\max\\{0, V_{\\min} - \\|v_{k+1}\\| \\}\right)^2$$

where $\\|v_{k+1}\\| = \\sqrt{v_{x,k+1}^2 + v_{y,k+1}^2}$.

5) Obstacle soft-avoidance (optional)

For each obstacle the planner adds a soft penalty when predicted distance is inside a safety margin:

$$J^{\\text{obs}}_k = \\sum_{o\\in O} W_{\\text{obs}} \\; \\left(\\max\\{0, r_o + d_{\\text{safety}} - d_{k+1,o}\\}\right)^2$$

where $d_{k+1,o}$ is the distance between the predicted position and obstacle center $o$, $r_o$ is the obstacle radius, and $d_{\\text{safety}}$ is an extra buffer (the code uses `obs_radius + 5.0` as buffer).

Notes:

- The code previously contained sailing-efficiency terms that used apparent wind inside the cost; these were removed or disabled for numeric stability because they required environment objects (true wind) to be passed into symbolic expressions. Including environment-dependent terms is possible but requires passing wind/wave/time into the CasADi formulation as parameters to avoid free variables.
- `ca.fmax` is used to implement the `max{0, ...}` operator in a CasADi-safe way.


### 6. Constraints

- Dynamics continuity: $x_{k+1} = f\\_dyn(x_k, u_k)$ enforced with equality constraints in Opti.
- Box constraints: actuator and tilt limits — rudder/sail bounded by `MAX_RUDDER`, `MAX_SAIL`; roll/pitch limited to safe tilt angles.
- Initial state equality: the first column of `X` is set to the current measured state.


### 7. Solver & options

- Solver: IPOPT via CasADi `opti.solver('ipopt', ...)`.
- Typical options tuned in the code to improve robustness: reduced tolerances, monotone mu strategy, `nlp_scaling_method` set to gradient-based, and moderate maximum iterations. Example options set in `mpc_path_planner.py`:

```
p_opts = {"print_time": 0, "verbose": False}
s_opts = {
  "max_iter": 500,
  "tol": 1e-4,
  "acceptable_tol": 1e-4,
  "constr_viol_tol": 1e-3,
  "nlp_scaling_method": "gradient-based",
}
```

These are pragmatic defaults — scaling and warm starting are recommended for improved reliability.


### 8. Implementation notes and CasADi issues encountered

1. Mixing Python/numpy math (`math.sin`, `math.cos`, `np.exp`, `abs`) with CasADi symbolic types causes runtime errors (CasADi cannot evaluate truth values or produce derivatives when Python conditionals or numeric-only functions are used on symbolic expressions). To solve this the repository now uses small wrapper helpers that detect CasADi types and call `ca.sin`, `ca.cos`, `ca.exp`, `ca.fabs`, `ca.sqrt`, etc., for symbolic inputs while retaining numeric paths for plain floats.

2. Python control flow on symbolic expressions (e.g., `if speed != 0:` or `while err > pi:`) was replaced with `ca.if_else` or algebraic angle-wrapping functions using `atan2(sin(), cos())` to avoid evaluation of symbolic truth values.

3. A common failure mode is creating a CasADi `Function` or Opti problem that references Python-scope objects (e.g., `environment`, `cur_time`, or `TrueWind` objects) — CasADi interprets those as free symbolic variables and raises `variables ... are free` errors. The solution is to either pass environment pieces explicitly as CasADi `MX`/`SX` parameters or keep the dynamics self-contained (the pragmatic approach used here).

4. The cost must be kept numerically well scaled. Non-differentiable operations or very large weights can cause IPOPT to see NaNs in gradients; smoothing, weight normalization and bounding terms help.


### 9. Practical recommendations

1. If fidelity is required, convert the full dynamics into a CasADi function and explicitly add wind/wave/time as parameters to the Opti problem so all symbolic inputs are declared. This increases NLP size but allows accurate force modeling across the horizon.
2. Add state and input scaling (normalize states to O(1) magnitudes) to improve conditioning for the solver.
3. Warm start the Opti problem using the previous solution (set `opti.set_initial(X, X_prev)` and `opti.set_initial(U, U_prev)`).
4. Add a small quadratic regularizer on states/controls to prevent unbounded derivatives and avoid NaNs.
5. Add unit tests for the helper functions (sign, sail_angle, lateral force) ensuring both numeric and CasADi symbolic paths produce expected outputs.


### 10. How to run and debug

1. From the project root (venv activated):

```bash
python src/run.py
```

2. To debug Opti solve failures, catch the `opti.debug.value` after a failed `solve()` call (the code prints iterations and solver status). Check for NaNs in predicted states, and inspect large weights or divisions by very small numbers.

3. If you want full dynamics in MPC, convert `calculate_apparent_wind`, `calculate_sail_force`, etc. to accept CasADi symbolic parameters and pass those parameters to the Opti object.


### 11. Appendix — cost variables mapping (from code)

- `W_deviation_global` → $W_{\\text{dev}}$ (position tracking)
- `W_heading_trackable` → $W_{\\text{yaw}}$ (heading tracking)
- `W_rudder_change`, `W_sail_change` → $W_{\\delta r}, W_{\\delta s}$ (smoothness)
- `W_Stall` → $W_{\\text{stall}}$ (stall prevention)
- `W_obstacle` → $W_{\\text{obs}}$ (obstacle avoidance)


### 12. Next steps (recommended)

1. Decide between full-dynamics-in-MPC vs simplified dynamics and implement the parameterized full-dynamics path if you need more fidelity.
2. Add scaling and warm-start to the Opti solver.
3. Add a small test-suite to verify CasADi-compatible helper functions.


---

Report generated: automated summary of the MPC path planner and its cost function.
