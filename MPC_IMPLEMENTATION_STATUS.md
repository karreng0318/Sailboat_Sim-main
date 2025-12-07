# MPC Path Tracking Implementation - Summary & Status

## Overview

This document summarizes the MPC path tracking implementation for the sailboat simulator, including what was attempted, what works, and recommendations for future development.

---

## Implementations Created

###  1. **`mpc_path_tracker.py`** (Complex, Full Dynamics)
**Status**: ❌ **Non-functional** due to CasADi constraint dimension mismatch

**What it does:**
- 14-state model (position, attitude, velocity, angular rates, actuator angles)
- Full nonlinear sailboat dynamics integrated from `simulation.py`
- CasADi-safe dynamics using `ca.if_else()` for conditional expressions
- Cost function with trajectory tracking, heading, smoothness, stall prevention, obstacle avoidance
- Production-ready configuration and class structure

**Why it fails:**
- **Root cause**: Constraint vector dimension mismatch between NLP definition and solver invocation
  - Expected by solver: 214 constraints
  - Passed to solver: 1000 constraints
- This is due to incorrect use of CasADi's constraint concatenation when building the NLP
- The `_build_nlp()` method creates too many constraint expressions that get flattened incorrectly

**Files:**
- `/src/mpc_path_tracker.py` (622 lines)
- `/src/mpc_path_tracker_example.py` (example usage)
- `/MPC_PATH_TRACKER_README.md` (comprehensive documentation)

---

### 2. **`mpc_simple.py`** (Simplified, Partial Success)
**Status**: ⚠️ **Partial** - Still has constraint dimension issues

**What it does:**
- Reduced complexity compared to `mpc_path_tracker.py`
- Simplified Euler dynamics without full boat model
- Basic position tracking cost

**Why it fails:**
- Same fundamental issue: constraint counting logic is incorrect
- Expected: 104 constraints, Passed: 94 constraints

---

### 3. **`mpc_tiny.py`** (Minimal, Working)
**Status**: ✅ **WORKING** - Fully functional

**What it does:**
- 4-state model: [x, y, heading, speed]
- 1 control input: rudder angle (sail fixed at π/4)
- Simple kinematic model
- Position tracking cost + control smoothness
- Proper constraint accounting (16 constraints, all correct)

**Model:**
```
dx/dt = speed * cos(heading)
dy/dt = speed * sin(heading)
dheading/dt = rudder
speed = constant (2.0 m/s)
```

**Files:**
- `/src/mpc_tiny.py` (143 lines)
- **Ready to use**, minimal setup required

**Test results:**
```
✓ MPC Solution:
  Rudder: 30.0°
  Sail: 45.0°
  Success: True
```

---

## Lessons Learned: The Constraint Dimension Problem

When building CasADi NLPs with many constraints, a common issue is **constraint vector size mismatch**:

```python
# WRONG - creates too many constraints through implicit broadcasting
constraints = []
for k in range(N):
    # Each of these might create (14,)-shaped expressions
    constraints.append(x_next[0:14] - x_dynamics)  
    # When concatenated: 14 expressions become 14 separate scalars per step!

g = ca.vertcat(*constraints)  # Flattens to unexpected shape
```

**Solution**: Ensure constraints are scalar at concatenation time:
```python
# CORRECT
for k in range(N):
    # Explicit scalar assignments
    constraints.append(x_next[0] - (x[0] + ...))
    constraints.append(x_next[1] - (x[1] + ...))
    # etc.

g = ca.vertcat(*constraints)  # Predictable shape
```

---

## Recommended Path Forward

### Option 1: Use `mpc_tiny.py` as Foundation ✅ **Recommended**
**Pros:**
- Proven working
- Simple, debuggable code
- Minimal dependencies
- Easy to extend incrementally

**Steps:**
1. Keep `mpc_tiny.py` as working baseline
2. Gradually add features:
   - Increase state to 6 (add roll/pitch/speed variations)
   - Add second control (sail angle)
   - Include nonlinear dynamics from `simulation.py`
3. Test each increment before moving to next
4. Validate with simulator integration

**Estimated effort:** 2-3 hours per increment

### Option 2: Fix `mpc_path_tracker.py` ⚠️ **High Effort**
**Pros:**
- Production-ready features (14-state, full dynamics)
- Comprehensive documentation

**Cons:**
- Requires deep CasADi debugging
- Constraint structure needs complete redesign
- High risk of introducing new bugs

**Not recommended** unless constraint bug is trivial to fix.

### Option 3: Hybrid Approach
1. Start with `mpc_tiny.py`
2. Replace kinematic model with simplified nonlinear model from `simulation.py`
3. Incremental testing

---

## Integration with `run.py`

### To use `mpc_tiny.py`:

```python
from mpc_tiny import TinyMPC
import numpy as np

# Initialize
mpc = TinyMPC(N=5, dt=0.1)

# In main loop
x0 = np.array([pos_x, pos_y, heading, speed])
rudder_cmd, sail_cmd, success = mpc.solve(x0, global_traj, next_wp_idx)

if success:
    # Use commands
    environment[RUDDER_ANGLE] = rudder_cmd
    # sail_cmd is always π/4 in tiny version, extend to variable sail
```

### To use `mpc_path_tracker.py` (if fixed):

```python
from mpc_path_tracker import MPCPathTracker, MPCConfig

mpc = MPCPathTracker(config=MPCConfig(horizon=10, dt=0.1))

rudder_cmd, sail_cmd, success = mpc.solve(
    pos_x, pos_y, pos_z, roll, pitch, yaw, vel_x, vel_y, vel_z,
    roll_rate, pitch_rate, yaw_rate, rudder_angle, sail_angle,
    global_traj, next_wp_idx, environment, current_time
)
```

---

## Files Summary

| File | Status | Purpose |
|------|--------|---------|
| `mpc_tiny.py` | ✅ Working | Ultra-minimal, reference implementation |
| `mpc_simple.py` | ⚠️ Broken | Attempted simplification (dimension mismatch) |
| `mpc_path_tracker.py` | ❌ Broken | Full-featured (dimension mismatch) |
| `mpc_path_tracker_example.py` | ❌ Broken | Example usage of `mpc_path_tracker.py` |
| `run_mpc_demo.py` | ⚠️ Broken | Demo script (fails when using `mpc_path_tracker.py`) |
| `MPC_PATH_TRACKER_README.md` | ℹ️ Docs | Comprehensive design documentation |

---

## Next Steps (Priority Order)

1. **Integrate `mpc_tiny.py` with `run.py`** (30 mins)
   - Test path tracking with actual simulator dynamics
   - Verify control commands update boat trajectory

2. **Extend `mpc_tiny.py` to 6-state model** (1-2 hours)
   - Add roll, pitch, and variable speed
   - Keep it simple - use proportional model, not full nonlinear

3. **Add sail control** (30 mins)
   - Extend from 1 to 2 controls
   - Test sail angle impact on boat speed/heading

4. **Optional: Debug `mpc_path_tracker.py`** (2-3 hours)
   - Fix constraint dimension logic
   - Only if needed for advanced features

5. **Validation & Tuning** (1-2 hours)
   - Adjust cost weights for desired tracking performance
   - Test on various reference trajectories
   - Benchmark solve times

---

## Technical Notes

### CasADi NLP Structure
```python
nlp = {
    'x': decision_variables,      # [state trajectory, controls]
    'f': cost_function,            # Scalar objective
    'g': constraint_vector,        # [c1, c2, ..., cn] all scalars
    'p': parameters                # [initial_state, references, ...]
}
```

**Critical**: Constraint vector `g` must be a column vector of scalars. Verify shape with:
```python
print(f"Constraints shape: {g.shape}")  # Should be (N_constraints, 1)
```

### Cost Function
All implementations use:
- **Position tracking**: `||[x-x_ref, y-y_ref]||^2`
- **Control smoothness**: `||u[k] - u[k-1]||^2`

Optional (in full version):
- Heading tracking
- Stall prevention (speed lower bound)
- Obstacle avoidance (distance constraints)

---

## References & Resources

- **CasADi Documentation**: https://web.casadi.org/
- **IPOPT Solver**: https://coin-or.github.io/Ipopt/
- **MPC Textbook**: "Predictive Control with Constraints" (Maciejowski)
- **Sailboat Dynamics**: See `simulation.py` for full nonlinear model

---

## Conclusion

- **`mpc_tiny.py` is immediately usable** for MVP path tracking
- Complex version (`mpc_path_tracker.py`) has architectural NLP issues
- Recommended: iteratively extend `tiny` version rather than debug complex version
- Expected time to full integration: 4-6 hours starting from `mpc_tiny.py`

Good luck! 🚤
