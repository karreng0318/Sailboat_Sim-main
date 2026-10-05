# Equations: RL maneuver waypoints → spline → LinearMPC

Exact mappings implemented in the current stack
(`SailboatRLManeuverWaypointEnv` → Catmull-Rom → LinearMPC).
Numeric defaults are the v17 train/eval values
(`scripts/run_rl_maneuver_waypoints_lookahead_v17.sh`) unless noted.
v14–v16 used \(\Delta s \in [12, 35]\,\mathrm{m}\) and \(R_{\max}=55\,\mathrm{m}\).

Sources:

- `src/sailboat_rl_maneuver_waypoint_env.py`
- `src/local_spline_planner.py`
- `src/mpc_linear_from_yaml.py`
- `src/sailboat_gym_env.py`
- `src/sail_control.py`
- `src/path_guidance.py`
- `src/train_rl_maneuver_waypoints.py`

---

## 1. Hierarchy

Every **decision** (\(T_p = 5\,\mathrm{s}\)) the policy outputs a local plan.
Every **plant step** (\(\Delta t = 0.1\,\mathrm{s}\), 50 substeps per decision)
LinearMPC tracks that plan. Sail is **not** an RL action.

```
global path (reward / progress s only)
  → π(o): MPC: n = 2 waypoints (Δs, lateral)
           SMC: a ∈ [-1,1] heading offset on LOS ψ_d  (§12)
  → Catmull-Rom → ~10 knots          (MPC only)
  → LinearMPC (XY) **or** base YawSMC (heading) → rudder
  → AWA LUT → sail
  → nonlinear ODE (simulation.solve)
```

FOLLOW ablation: \(\mathbf{a} = \mathbf{0}\) → on-path inner loop.
`--rudder-law smc` uses §11–§12. Tune FOLLOW+SMC before training RL.

---

## 2. Path frame

Polyline \(\gamma(s)\), \(s \in [0, L]\). Projection of the boat \((p_x, p_y)\):

\[
s^\star = \arg\min_s \bigl\| (p_x, p_y) - \gamma(s) \bigr\|_2
\]

Path tangent \(\theta(s)\). Left-hand unit normal:

\[
\mathbf{n}(s) = \bigl(-\sin\theta(s),\; \cos\theta(s)\bigr)
\]

Unsigned and signed cross-track:

\[
e_\perp = \bigl\| (p_x, p_y) - \gamma(s^\star) \bigr\|_2
\]

\[
e_\perp^{\mathrm{sgn}} = -(p_x - x^\star)\sin\theta + (p_y - y^\star)\cos\theta
\]

Angle wrap:

\[
\mathrm{wrap}_\pi(a) = (a + \pi) \bmod 2\pi - \pi
\]

Lookahead heading \(\theta_{\mathrm{ref}}\) is the path tangent a distance
\(\max(10,\, 5V)\) metres ahead, with \(V = \sqrt{v_x^2 + v_y^2}\).
Heading error:

\[
e_\psi = \mathrm{wrap}_\pi(\theta_{\mathrm{ref}} - \psi)
\]

Net forward progress (no circling credit). After clipping the raw arc increment
to \(\pm(1.5 V\Delta t + 0.5)\) and accumulating signed arc \(s^{\mathrm{signed}}\):

\[
\Delta s^+_t = \max\bigl(0,\; s^{\mathrm{signed}}_t - s^{\mathrm{max}}_{t-1}\bigr)
\]

\[
s^{\mathrm{max}}_t = \max(s^{\mathrm{max}}_{t-1},\, s^{\mathrm{signed}}_t)
\]

---

## 3. Wind and no-go

True-wind **velocity** points toward \(\psi_w\). Wind **from**:

\[
\psi_{\mathrm{from}} = \psi_w + \pi
\]

True-wind angle and no-go half-angle \(\beta = 45^\circ = \pi/4\):

\[
\mathrm{TWA} = \mathrm{wrap}_\pi(\psi - \psi_{\mathrm{from}})
\]

Upwind blend on a heading \(\theta\):

\[
\alpha_{\mathrm{up}}(\theta)
= \mathrm{clip}\Biggl(
  \frac{\beta - \bigl|\mathrm{wrap}_\pi(\theta - \psi_{\mathrm{from}})\bigr|}{\beta},
  \; 0,\; 1
\Biggr)
\]

\(\alpha_{\mathrm{up}} = 1\): course dead upwind. Gate \(\alpha_{\mathrm{gate}} = 0.25\).

Effective upwind used by the gate, observation, and corridor reward is the
**worse of now and the path heading \(80\) and \(150\,\mathrm{m}\) ahead**:

\[
\alpha_{\mathrm{eff}}
= \max\bigl(
  \alpha_{\mathrm{up}}(\theta_{\mathrm{ref}}),\;
  \alpha_{\mathrm{up}}(\theta(s^\star + 80)),\;
  \alpha_{\mathrm{up}}(\theta(s^\star + 150))
\bigr)
\]

FOLLOW is forced unless the path is unsailable **and** tracking is unhealthy,
or the boat is lost (CTE \(>25\,\mathrm{m}\) / stall / spin). Upcoming no-go
alone does not unlock RL.

\[
\text{force FOLLOW}
\iff
\neg\bigl(\alpha_{\mathrm{eff}}\ge\alpha_{\mathrm{gate}}
\;\wedge\;
\neg\mathrm{healthy}\bigr)
\;\wedge\;
\neg\mathrm{lost}
\]

Tracking is healthy when \(V \ge 1.25 V_{\min}\), \(e_\perp \le 10\,\mathrm{m}\),
and not spinning at low speed (\(V_{\min} = 0.45\,\mathrm{m/s}\)).
The observation still has a single `upwind` feature (\(\alpha_{\mathrm{eff}}\));
action dim is unchanged (\(n=2\)).

---

## 4. Policy action \(\to\) waypoints

Action \(\mathbf{a} \in [-1, 1]^{2n}\) with \(n = 2\):

\[
a_i = \bigl(\Delta s_i^{\mathrm{n}},\; \ell_i^{\mathrm{n}}\bigr),
\quad i = 1, 2
\]

Speed scale and lateral cap (\(\ell_{\max} = 25\,\mathrm{m}\)):

\[
c_V = \mathrm{clip}(V / V_{\min},\; 0.55,\; 1)
\]

Spacing \(\Delta s_i \in [12, 50]\,\mathrm{m}\) (v17; v14–v16 used \(35\,\mathrm{m}\)):

\[
\Delta s_i = 12 + \tfrac12\bigl(\Delta s_i^{\mathrm{n}} + 1\bigr)\,(\Delta s_{\max} - 12)
\]

Raw lateral, then consecutive-WP jump limit \(8\,\mathrm{m}\):

\[
\ell_i^{\mathrm{raw}} = \ell_i^{\mathrm{n}}\, c_V\, \ell_{\max}
\]

\[
\bigl|\ell_i - \ell_{i-1}\bigr| \le 8\,\mathrm{m}
\]

Sign dwell: if \(\lvert\mathrm{mean}\,\ell^{\mathrm{raw}}\rvert > 0.15\, c_V \ell_{\max}\),
keep one corridor side for 4 decisions (flip penalty in §8).

Waypoint \(i\) at arc \(s_i = \min(L,\, s_{i-1} + \Delta s_i)\) (open paths):

\[
\mathbf{p}_i = \gamma(s_i) + \ell_i\, \mathbf{n}(s_i)
\]

If \(\lvert\ell_i\rvert > 0.5\,\mathrm{m}\) and the boat is still near the path
(\(< 12\,\mathrm{m}\)), clip \(\lVert\mathbf{p}_i - \mathbf{p}_{\mathrm{boat}}\rVert\)
to \(R_{\max}\) (\(100\,\mathrm{m}\) in v17, \(55\,\mathrm{m}\) in v14–v16)
and back-solve \(\ell_i\).

FOLLOW: \(\ell_i = 0\), knots every \(20\,\mathrm{m}\) on \(\gamma\)
(`build_offset_waypoints`).

---

## 5. Catmull-Rom local plan

Uniform Catmull-Rom between consecutive waypoints (densify \(= 6\) unless
heading jump \(> 40^\circ\)):

\[
\begin{aligned}
\mathbf{r}(t) = \tfrac12 \bigl[
&(2\mathbf{P}_1)
+ (-\mathbf{P}_0 + \mathbf{P}_2)\, t \\
&+ (2\mathbf{P}_0 - 5\mathbf{P}_1 + 4\mathbf{P}_2 - \mathbf{P}_3)\, t^2 \\
&+ (-\mathbf{P}_0 + 3\mathbf{P}_1 - 3\mathbf{P}_2 + \mathbf{P}_3)\, t^3
\bigr],
\quad t \in [0, 1]
\end{aligned}
\]

Ghost endpoints: \(\mathbf{P}_0 = 2\mathbf{P}_1 - \mathbf{P}_2\) at the start,
\(\mathbf{P}_3 = 2\mathbf{P}_2 - \mathbf{P}_1\) at the end.

Resample to \(T = 10\) equal-arc knots. Soft curvature cap at speed
\(v = \max(0.5, V)\): implied yaw rate \(\le 0.35\,\mathrm{rad/s}\).
If the next heading change \(\Delta\psi / (ds/v)\) exceeds that, the next
knot is rotated onto the cone and segment length is kept.

Knot state filled from the polyline: \((x, y, \psi, v, \dot\psi)\).

---

## 6. LinearMPC (rudder)

Horizon \(N = 50\), \(\Delta t = 0.1\,\mathrm{s}\). Discrete LTI
(\(A_d = I + \Delta t A\), \(B_d = \Delta t B\)):

\[
\mathbf{x}_{k+1} = A_d \mathbf{x}_k + B_d \mathbf{u}_k
\]

\[
\mathbf{x} = (p_x, p_y, \psi, v_x, v_y, r, \delta, \sigma),\qquad
\mathbf{u} = (\delta_{\mathrm{cmd}}, \sigma_{\mathrm{cmd}})
\]

Continuous \(A, B\) (forward Euler). Positions integrate velocities;
yaw integrates yaw rate; surge/sway/yaw-rate first-order damping from YAML
(\(\tau_x =\) `ALONG_DAMPING`, etc.); actuator first-order lags; rudder
couples into \(v_y\) and \(r\); sail into \(v_x\) and \(r\).

**Waypoint mode** (this env): reference at step \(k\) is local-knot index
\(1 + k \bmod T\) — **positions only**. Yaw / velocity / actuator refs stay 0.

\[
x^{\mathrm{ref}}_{0,k} = x_{(1+k)\bmod T},\qquad
x^{\mathrm{ref}}_{1,k} = y_{(1+k)\bmod T}
\]

Cost (CasADi; \(R_\Delta = 0\) in the path-1 table weights):

\[
\begin{aligned}
J = \sum_{k=0}^{N-1} \Biggl(
&\lVert \mathbf{x}_{k+1} - \mathbf{x}^{\mathrm{ref}}_k \rVert_Q^2
+ \lVert \mathbf{u}_k \rVert_R^2 \\
&+ W_{\mathrm{ng}}\,
\exp\Biggl(
  -\frac{\bigl(\lvert\mathrm{wrap}_\pi(\psi_k - \psi_w)\rvert - \pi\bigr)^2}{2\phi^2}
\Biggr)
\Biggr)
\end{aligned}
\]

Weights (`LinearMPCConfig` / `run_py_path1_mpc`):

| Symbol | Value |
|--------|-------|
| \(Q_{pp}\) | 40 |
| \(Q_{\psi\psi} = Q_{vv} = Q_{\mathrm{act}}\) | 1000 |
| \(R\) | \(1000\, I_2\) |
| \(W_{\mathrm{ng}}\) | 50 |
| \(\phi\) | \(10^\circ\) |
| \(\lvert\delta\rvert\) | \(\le 60^\circ\) |

The no-go term in waypoint (table) mode **peaks near dead downwind**
(\(\lvert\psi - \psi_w\rvert \approx \pi\)), not dead upwind.

**Sail from MPC is discarded.** First rudder \(\delta^\star_0\) is applied, then
low-pass

\[
\delta \leftarrow \alpha\delta + (1-\alpha)\delta^\star
\]

with \(\alpha =\) `RUNPY_CMD_SMOOTH_ALPHA`.

---

## 7. Sail (not RL)

Apparent-wind angle \(\alpha_{\mathrm{AW}}\). Two-point hysteresis LUT (`aw_lut`, v16):

\[
\sigma =
\begin{cases}
41^\circ & \lvert\alpha_{\mathrm{AW}}\rvert \le 50^\circ \\
48^\circ & \lvert\alpha_{\mathrm{AW}}\rvert \ge 90^\circ \\
\sigma_{\mathrm{prev}} & \text{otherwise}
\end{cases}
\]

Do **not** use analytic `sail_angle(AWA)` (`apparent_wind`): it sheets \(\sim 0^\circ\)–\(34^\circ\)
upwind and \(\sim 90^\circ\) on a run, which this LinearMPC cannot track.

---

## 8. Observation

Dimension \(d = 16 + 2n + 2 = 22\) for \(n = 2\). Base 16 from `_obs_from_err`,
then last raw action, then mean \(\lvert\ell\rvert\) and \(\alpha_{\mathrm{up}}\).
Hull speed \(V_h\); true-wind strength \(U_w\).

\[
\begin{aligned}
o = \bigl[
& e_\perp / 25,\;
e_\psi / \pi,\;
V / V_h,\;
\sin\psi,\; \cos\psi,\;
\sin\theta_{\mathrm{ref}},\; \cos\theta_{\mathrm{ref}}, \\
& \sin\alpha_{\mathrm{AW}},\; \cos\alpha_{\mathrm{AW}},\;
\lvert\mathbf{v}_{\mathrm{AW}}\rvert / U_w,\;
\sin\psi_w,\; \cos\psi_w, \\
& \delta / \delta_{\max},\;
\sigma / \sigma_{\max},\;
s / L,\;
\mathrm{clip}(r / 1.5,\, -5,\, 5), \\
& \mathbf{a}_{\mathrm{prev}},\;
\overline{\lvert\ell\rvert} / \ell_{\max},\;
\alpha_{\mathrm{up}}(\theta_{\mathrm{ref}})
\bigr]
\end{aligned}
\]

Then SB3 `VecNormalize` (obs clip 10).

PPO (`train_rl_maneuver_waypoints.py`): `MlpPolicy` net \([256, 256, 256]\),
\(\gamma = 0.99\), \(\eta = 2.5\times 10^{-4}\), \(n_{\mathrm{steps}} = 1024\),
batch \(256\), entropy coefficient \(0.02\).

---

## 9. Reward

Summed over the 50 plant steps in a decision. Weights:

| Weight | Value | Role |
|--------|-------|------|
| \(w_{\mathrm{cte}}\) | 0.025 | cross-track |
| \(w_{\mathrm{vmg}}\) | 0.9 | upwind VMG |
| \(w_{\mathrm{lat}}\) | 0.35 | prefer FOLLOW on reach |
| \(w_{\mathrm{cor}}\) | 0.15 | \(\sim 18\,\mathrm{m}\) corridor |
| \(w_{\mathrm{move}}\) | 0.12 | speed |
| \(w_{\mathrm{stall}}\) | 0.8 | stall / spin |
| \(w_{\mathrm{flip}}\) | 1.0 | corridor side change |
| \(w_{\mathrm{sp}}\) | 0.08 | WP spacing |
| \(w_{\mathrm{turn}}\) | 0.25 | sharp plan turns |

Per plant step:

\[
\begin{aligned}
r &= 1.3\, \Delta s^+
+ w_{\mathrm{move}} \min(V, V_h)
- w_{\mathrm{cte}}\, c_{\mathrm{cte}}\, e_\perp \\
&\quad + w_{\mathrm{vmg}}\, \alpha_{\mathrm{up}} \max\bigl(\min(V, V_h)\cos e_\psi,\, 0\bigr)
\end{aligned}
\]

CTE softened when a corridor is allowed
(\(\alpha_{\mathrm{eff}} > \alpha_{\mathrm{gate}}\) or not healthy):

\[
c_{\mathrm{cte}} = 1 - 0.85 \cdot \mathbf{1}_{\mathrm{corridor}} \cdot
\min\bigl(1,\, \overline{\lvert\ell\rvert} / \ell_{\max}\bigr)
\]

- Healthy reach/run:
  \(-w_{\mathrm{lat}}(1 - \alpha_{\mathrm{up}})\, \overline{\lvert\ell\rvert} / \ell_{\max}\)
  (prefer FOLLOW).
- Upwind or stuck:
  \(+ w_{\mathrm{cor}}\, \alpha_{\mathrm{up}} \max\bigl(0,\, 1 - \lvert\overline{\lvert\ell\rvert} - 18\rvert / \ell_{\max}\bigr)\)
  (prefer \(\sim 18\,\mathrm{m}\) corridor).
- Irons: if \(\lvert\mathrm{TWA}\rvert < \beta\), subtract \(0.45\,(\beta - \lvert\mathrm{TWA}\rvert)\).
- Stall: if \(V < V_{\min}\), subtract \(w_{\mathrm{stall}} \bigl((V_{\min} - V)/V_{\min}\bigr)^2\);
  extra if \(\lvert r\rvert > 0.35\,\mathrm{rad/s}\).
- Checkpoint capture: \(+12\).

Once per decision, before the plant loop:

- Flip: \(-w_{\mathrm{flip}}\) if corridor side changed.
- Spacing: for each consecutive pair with \(d_i < 12\,\mathrm{m}\),
  \(+ w_{\mathrm{sp}}(12 - d_i)/12\) (added as a penalty).
- Turn: successive plan legs with turning angle \(\varphi > 50^\circ\)
  contribute \(w_{\mathrm{turn}}(\varphi - 50^\circ)/\pi\).

---

## 10. Timing and spaces

| Quantity | Value |
|----------|-------|
| Decision period \(T_p\) | \(5\,\mathrm{s}\) |
| Plant \(\Delta t\) | \(0.1\,\mathrm{s}\) |
| Substeps / decision | 50 |
| Train episode | \(700\,\mathrm{s}\) |
| Eval episode | \(1400\,\mathrm{s}\) |
| Action | \(\mathbb{R}^{4}\), box \([-1, 1]\) |
| Observation | \(\mathbb{R}^{22}\) (then VecNormalize) |
| Parallel envs | 2 |

---

## 11. Base yaw SMC (rudder)

Source: `src/smc_yaw_controller.py` (`YawSMC`, `compute_yaw_fr_gr`).
Wired in `SailboatRLManeuverWaypointEnv` when `rudder_law="smc"`.
Sail is **not** SMC; AWA LUT still sets \(\sigma\).

### 11.1 Heading reference (not a tunable gain)

Local plan polyline \(\gamma_{\mathrm{loc}}(s)\). Lookahead

\[
L = \max\bigl(10,\; 5V\bigr)\,\mathrm{m},
\qquad
\psi_d = \theta_{\mathrm{loc}}(s^\star + L).
\]

Reference derivatives (backward Euler, \(\Delta t = 0.1\,\mathrm{s}\)):

\[
\dot\psi_d[k]
=
\frac{\mathrm{wrap}_\pi\bigl(\psi_d[k]-\psi_d[k-1]\bigr)}{\Delta t},
\qquad
\ddot\psi_d[k]
=
\frac{\dot\psi_d[k]-\dot\psi_d[k-1]}{\Delta t}.
\]

First step: \(\dot\psi_d=\ddot\psi_d=0\).

### 11.2 Affine yaw model used by the law

The plant yaw equation is treated as

\[
\dot r = f_r + g_r\,\delta,
\qquad
r = \dot\psi.
\]

\(f_r\) is every yaw moment **except rudder**, divided by \(I_z\):

\[
f_r
=
\frac{
  N_{\mathrm{damp}}
  + F_{s,y}\,l_{s}
  + F_{s,x}\sin\sigma_{\mathrm{true}}\,l_{m}
  + F_{\ell,y}\,l_{\ell}
}{I_z}.
\]

Rudder side force is taken linear in angle (same \(2\pi\) slope as `calculate_rudder_force`):

\[
\frac{\partial F_{r,y}}{\partial\delta}
=
2\pi\cdot\tfrac12\rho V_{\mathrm{eff}}^2 A_r,
\qquad
g_r
=
-\frac{1}{I_z}
\frac{\partial F_{r,y}}{\partial\delta}\,l_r
=
-\frac{\rho\pi A_r l_r}{I_z}\,V_{\mathrm{eff}}^2.
\]

\(g_r<0\): positive rudder decreases \(r\). Floors:

\[
V_{\mathrm{eff}}=\max(V,\,V_{\mathrm{floor}}),
\qquad
\lvert g_r\rvert \ge \lvert g_r(V_{\mathrm{floor}})\rvert.
\]

Constants from `sim_params_config.yaml`:
\(I_z=1066\), \(A_r=0.13\,\mathrm{m}^2\), \(l_r=1.24\,\mathrm{m}\), \(\rho=1000\).
Then \(\lvert g_r\rvert \approx 0.058\) at the floor and \(\approx 3.0\) at \(V=2.5\,\mathrm{m/s}\).

### 11.3 Sliding variable and law (as coded)

\[
e_\psi = \mathrm{wrap}_\pi(\psi_d-\psi),
\qquad
\dot e_r = r-\dot\psi_d,
\qquad
s = \dot e_r + \lambda\, e_\psi.
\]

Note: \(\dot e_r\) is **not** \(\dot e_\psi\). For \(e_\psi=\psi_d-\psi\) one would have \(\dot e_\psi=\dot\psi_d-r=-\dot e_r\). With the current \(\lambda\) this barely matters (see 11.5).

Saturation (boundary layer):

\[
\mathrm{sat}(z)=\mathrm{clip}(z,-1,1),
\qquad
z = s/\phi.
\]

Control (then clip):

\[
\delta
=
\mathrm{clip}\Biggl(
\frac{1}{g_r}\Bigl(
\ddot\psi_d - f_r - \lambda(r-\dot\psi_d) - k\,\mathrm{sat}(s/\phi)
\Bigr),
\;-\delta_{\max},\;\delta_{\max}
\Biggr).
\]

Applied command is still low-pass smoothed:

\[
\delta_{\mathrm{app}}
\leftarrow
\alpha\,\delta_{\mathrm{app}}+(1-\alpha)\,\delta,
\qquad
\alpha=0.01.
\]

In the RL env \(\delta_{\max}=60^\circ\) (`MPC_RUDDER_LIMIT_RAD`).
Standalone `YawSMC` default is \(85^\circ\).

### 11.4 Current gains (`YawSMC()` defaults)

| Symbol | Code | Value | Role |
|--------|------|-------|------|
| \(\lambda\) | `lambda_psi` | \(5\times 10^{-5}\,\mathrm{s}^{-1}\) | heading weight on \(s\) |
| \(k\) | `k_psi` | \(1000\) | reaching / robustness |
| \(\phi\) | `phi_psi` | \(0.12\,\mathrm{rad}\) (\(\approx 7^\circ\)) | chatter vs residual \(s\) |
| \(V_{\mathrm{floor}}\) | `speed_floor` | \(0.35\,\mathrm{m/s}\) | keep \(\lvert g_r\rvert>0\) |
| \(\delta_{\max}\) | `max_rudder_angle` | \(60^\circ\) in this env | actuator clip |

### 11.5 Why these defaults saturate

On the surface \(s\approx 0\), \(\lambda\approx 0\) so \(s\approx r-\dot\psi_d\): this is almost a **yaw-rate** SMC. Heading enters only through \(\psi_d(t)\) and the tiny \(\lambda e_\psi\).

The discontinuous term is \(k/g_r\). At hull speed \(\lvert k/g_r\rvert \approx 1000/3 \approx 330\,\mathrm{rad} \gg 60^\circ\), so \(\delta\) slams the stops. That is the smoke-test behaviour. Tune **\(k\)** first.

Suggested order (FOLLOW, path 1, winds \(-45\) then \(-135\)):

1. Drop \(k\) until the rudder is not always saturated (try \(k\in[1,20]\)).
2. Raise \(\lambda\) so heading error is actually on the surface (try \(\lambda\in[0.3,2]\,\mathrm{s}^{-1}\)). If you do this, switch \(\dot e\) to \(\dot\psi_d-r\) so \(s=\dot e_\psi+\lambda e_\psi\) is consistent.
3. Widen \(\phi\) if the rudder chatters (\(0.15\)–\(0.4\,\mathrm{rad}\)); tighten it only after \(k,\lambda\) work.
4. Leave \(V_{\mathrm{floor}}\) unless the boat starts from rest.

Standard consistent surface (recommended before a serious tune):

\[
e=\mathrm{wrap}_\pi(\psi_d-\psi),
\quad
s=\dot e+\lambda e=(\dot\psi_d-r)+\lambda e,
\quad
\delta=\frac{1}{g_r}\bigl(\ddot\psi_d-f_r+\lambda(\dot\psi_d-r)+k\,\mathrm{sat}(s/\phi)\bigr).
\]

Do **not** retune RL until FOLLOW+SMC CTE on path 1 / \(-45^\circ\) is in the same ballpark as FOLLOW+MPC.

---

## 12. SMC heading-offset / corridor points

### v19 (1-D offset)

Action \(\mathbf{a}\in[-1,1]\). Observation \(\mathbb{R}^{19}\).

\[
\delta\psi = a\cdot\delta\psi_{\max},
\qquad
\delta\psi_{\max}=45^\circ,
\qquad
\psi_d=\mathrm{wrap}_\pi\bigl(\psi_{\mathrm{LOS}}+\delta\psi\bigr).
\]

LOS used \(L=\max(20,\,V\cdot 10)\) m. Only wind \(+45^\circ\) beat FOLLOW.

### v20 (5 points + long LAD)

Action \(\mathbf{a}\in[-1,1]^{5}\). Observation \(\mathbb{R}^{23}\).
Five laterals at fixed \(\Delta s=25\,\mathrm{m}\) build a local corridor.
YawSMC tracks LOS on that polyline with

\[
L=\max(80,\,V\cdot 30)\quad\text{or a fixed }L=100\,\mathrm{m}.
\]

\(n=1\) still uses the v19 offset on the global path. Gate from §3 unchanged.
Train from scratch.

---

## 13. No-go clamp and the tack-side action (v21)

v20 could not beat upwind because nothing stopped the reference from pointing
into the no-go: on wind \(-135^\circ\) FOLLOW held \(\psi_d\) inside the no-go for
60/60 decisions at \(V\approx 0.37\) m/s, so extra laterals had nothing to act on.

### No-go clamp (plant side, helps FOLLOW too)

With \(\psi_w\) the direction the wind blows *from* and \(\sigma\in\{-1,+1\}\) the
committed tack side,

\[
|\mathrm{wrap}_\pi(\psi_d-\psi_w)| < 45^\circ
\;\Longrightarrow\;
\psi_d \leftarrow \mathrm{wrap}_\pi(\psi_w + \sigma\cdot 45^\circ).
\]

\(\sigma\) is committed, not recomputed: it is picked as the nearer limit to the
current \(\psi\) when the clamp first engages, released when the reference
becomes sailable, and flipped only when the boat is outside the beat corridor
(\(|e_{ct}|>40\) m) and no longer closing on the path, after a \(12\) s dwell.
That flip *is* a tack. The \(20^\circ/\mathrm{s}\) slew on \(\psi_d\) carries the
turn through the wind.

Supporting changes: way-on \(v_0=2.2\) m/s is now given on every start (upwind
starts are rotated to the nearer close-hauled heading first, instead of being
left at rest in irons), and the §3 gate holds an unlock for 8 decisions so it
cannot re-lock FOLLOW mid-maneuver.

FOLLOW on path 1, 300 s, \(L=100\) m:

| wind | lap (off → on) | mean \(V\) | irons |
| --- | --- | --- | --- |
| \(-135^\circ\) | 0.058 → 0.193 | 0.37 → 0.94 | 60/60 → 27/60 |
| \(-45^\circ,0^\circ,+45^\circ\) | unchanged | unchanged | 0/60 |

The clamp is a no-op whenever the reference is sailable, so reach and run are
bit-identical.

### Tack-side action

Action \(\mathbf{a}\in[-1,1]\). Observation \(\mathbb{R}^{19}\).

\[
\sigma_{\mathrm{RL}}=
\begin{cases}
0, & |a|<0.33\\
\mathrm{sign}(a), & \text{otherwise}
\end{cases}
\]

held for 8 decisions (40 s) after any change. \(\sigma_{\mathrm{RL}}=0\) hands the
side back to the corridor beat above; \(\pm 1\) pins the close-hauled limit and
overrides the corridor flip, so flipping the sign is an explicit tack command.
Sign flips are charged \(w_{\mathrm{sign flip}}\). Train from scratch
(`--smc-action-mode tack`).

---

## 14. Short maneuver LAD (v22)

v20 laterals could not rotate \(\psi_d\) out of the no-go: at \(L=100\) m a
25 m offset is only \(\tan^{-1}(25/100)\approx 14^\circ\). v22 keeps FOLLOW at
\(L=100\) m (the clamp beat of §13) and shortens LOS **only while RL laterals
are on**:

\[
L_{\mathrm{maneuver}}=20\,\mathrm{m},
\qquad
\tan^{-1}(25/20)\approx 51^\circ
\]

so a full-lateral command is sailable and the clamp releases. \(L=25\) m sat
at \(\approx 42^\circ\) TWA (still inside the no-go) because the LOS chord is
not a perfect right triangle.

Action is again \(\mathbf{a}\in[-1,1]^{5}\) (`--smc-action-mode laterals`).
The tack-side override is off, so a zero command still gets the FOLLOW zigzag.
Train from scratch.

---

## 15. Wide corridor + L-path (v23)

v22 laterals were capped at 25 m with \(\Delta s=25\) m, too tight for a held
beat. v23 widens the plan:

\[
|\mathrm{lat}|\le 50\,\mathrm{m},\qquad
\Delta s=50\,\mathrm{m},\qquad
|\Delta\mathrm{lat}|_{\mathrm{wp}}\le 40\,\mathrm{m},
\]

keeps \(L_{\mathrm{maneuver}}=20\) m, and trains on path 1 plus path 13, an open
L-corner \((0,0)\to(200,0)\to(200,200)\). The clamp corridor for FOLLOW flips
is raised to 60 m so it does not fight a wider RL beat. Train from scratch.
