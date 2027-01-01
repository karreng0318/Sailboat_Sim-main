# Roll-free plant

The evaluation runs the 6-DOF plant (`SAILBOAT_ROLL_DOF=1`). The published
Darmstadt parameters are unchanged in `sim_params_config.yaml`. Two behaviours
of that plant are not usable for heel scoring, so the default plant is the
corrected one. `SAILBOAT_PLANT=shipped` restores the published behaviour.

## What was wrong

- Roll inertia `moi_x = 25.6` kg m^2. Free decay in calm water has period
  0.60 s and a peak roll rate of 115 deg/s after a 15 deg release. The buoy
  wind-sea peak period is about 5 s.
- Linear buoyancy `force = -rho*g*A*(z - eta) + m*g` goes negative once the
  hull rises more than 0.22 m above the local surface. Negative buoyancy pulls
  the hull down and reverses the righting moment. Episodes also started at
  `z = 0` while the wave surface was already displaced, so some runs began
  with the hull clear of the water.
- On the shipped plant, SMC at wind 0 deg, seed 10 reached 73 deg of heel and
  753 deg/s of roll rate in the first 8 s. Wind -135 deg, seed 11 reached
  57 deg of pitch in the same window.

## What the default plant does

- Buoyancy is held at zero when the linear formula would go negative.
- Wet roll inertia is 330 kg m^2. The waterplane radius of gyration is
  `sqrt(0.256 / 1.6) = 0.40 m`, so a rectangular waterplane has beam 1.39 m.
  A sailing yacht's wet roll radius is about 0.62 to 0.78 of beam because the
  rig dominates roll inertia (Marchaj). The mid value 0.70 gives 0.97 m and
  `I = 350 * 0.97^2 = 330`. Calm-water decay period is 2.12 s.
- With roll free, the episode starts at the local wave height.

Heave damping and pitch inertia are unchanged. `SAILBOAT_MOI_X` overrides the
roll inertia for a sensitivity run.

## Check after the change

Calm-water roll decay: period 2.12 s, peak rate 32 deg/s.

Constant wind, seed 0, explicit tack, fixed plant:

| law | -135 | -45 | 0 | +45 |
|---|---|---|---|---|
| SMC | finished, board 21.7 m | finished, 16.9 m | finished, 9.8 m | finished, 8.4 m |
| PID | sailed off, board 57.8 m | finished, 7.2 m | finished, 11.0 m | finished, 11.1 m |
| linear MPC | finished, 9.2 m | finished, 6.6 m | finished, 7.5 m | finished, 5.2 m |

The earlier constant-wind numbers were measured on the shipped plant and are
not comparable. PID at -135 deg needs to be retuned on this plant.
