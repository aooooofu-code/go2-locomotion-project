# go2-locomotion-project
# Sim-to-Real Quadruped Locomotion

This project is based on the MuJoCo Playground course repository.

## Main Idea
The baseline policy only learns forward motion (vx).  
I extend command sampling to multi-directional commands (vx, vy, yaw).

---

## Key Modification

The main modification is changing the command sampling logic:

### Baseline
```python
# split random key
rng, key1, key2 = jax.random.split(rng, 3)

# sample time interval
time_until_next_cmd = jax.random.exponential(key1) * 5.0
steps_until_next_cmd = jnp.round(
    time_until_next_cmd / self.dt
).astype(jnp.int32)

# baseline command sampling (forward-only)
command = jax.random.uniform(
    key2,
    shape=(3,),
    minval=self._cmd_min,
    maxval=self._cmd_max
)
```
### Ours
```python
# multi-directional command sampling

# split random key
rng, key1, key2 = jax.random.split(rng, 3)

# sample time interval (same as baseline)
time_until_next_cmd = jax.random.exponential(key1) * 5.0
steps_until_next_cmd = jnp.round(
    time_until_next_cmd / self.dt
).astype(jnp.int32)

# stage-dependent command range
if self._command_stage_name == "stage_2":
    cmd_min = self._student_stage2_goal_min
    cmd_max = self._student_stage2_goal_max
else:
    cmd_min = self._cmd_min
    cmd_max = self._cmd_max

# sample command
command = jax.random.uniform(
    key2,
    shape=(3,),
    minval=cmd_min,
    maxval=cmd_max
)
```
