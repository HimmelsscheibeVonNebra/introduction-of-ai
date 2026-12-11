# P, PI and PID control: following a target
# A small cart must drive to a target position and stay there. A constant push
# (a slope) works against it. We try three controllers, P, PI and PID, and see
# what each one is good and bad at.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# %%
# One control decision by hand, with made-up numbers. A controller looks at the
# ERROR (target minus where we are) and turns it into a motor command:
#   P: proportional  -- push in proportion to the error right now
#   I: integral      -- add up all past errors: a small error that lasts gets noticed
#   D: derivative    -- how fast the error is changing: brake when we rush towards the target
kp, ki, kd = 10.0, 2.0, 3.0         # the three "gains": how strongly each part reacts
error = 0.5                         # we are still half a metre away from the target
error_sum = 0.8                     # the errors of the past, added up (multiplied by time)
error_change = -0.2                 # the error is shrinking: we are approaching the target
p_part = kp * error
i_part = ki * error_sum
d_part = kd * error_change
print(f"P part = {kp} x {error} = {p_part:.1f}")
print(f"I part = {ki} x {error_sum} = {i_part:.1f}")
print(f"D part = {kd} x {error_change} = {d_part:.1f}")
print(f"motor command = {p_part:.1f} + {i_part:.1f} + ({d_part:.1f}) = {p_part + i_part + d_part:.1f}")

# %%
# The cart. Its mass is 1 kg, friction slows it down, and a constant push of 0.5
# (a slope, or a wind) works against the motor. Every 0.01 s we update its speed
# and position, exactly like physics class: force -> speed -> position.
TARGET = 1.0                        # we want the cart at position 1.0 m
MASS, FRICTION, SLOPE = 1.0, 2.0, 0.5
DT, T_END = 0.01, 12.0              # time step and total time (seconds)


# Run the cart for T_END seconds with a PID controller; return the position and
# the motor command at every time step.
def simulate(kp, ki, kd):
    position, speed = 0.0, 0.0
    error_sum = 0.0
    previous_error = TARGET - position
    positions, commands = [], []
    for _ in range(int(T_END / DT)):
        error = TARGET - position
        error_sum = error_sum + error * DT
        error_change = (error - previous_error) / DT
        previous_error = error
        command = kp * error + ki * error_sum + kd * error_change
        force = command - FRICTION * speed - SLOPE
        speed = speed + force / MASS * DT
        position = position + speed * DT
        positions.append(position)
        commands.append(command)
    return np.array(positions), np.array(commands)


# %%
# Three controllers with the same P gain; I and D are added one by one.
controllers = {"P": (10.0, 0.0, 0.0), "PI": (10.0, 2.0, 0.0), "PID": (10.0, 2.0, 3.0)}
time = np.arange(int(T_END / DT)) * DT
results = {name: simulate(*gains) for name, gains in controllers.items()}

for name, (positions, commands) in results.items():
    errors = TARGET - positions
    overshoot = max(0.0, positions.max() - TARGET)           # how far past the target?
    final_error = errors[-100:].mean()                       # average error during the last second
    outside = np.flatnonzero(np.abs(errors) > 0.02 * TARGET)  # the moments more than 2% away
    settled = "never" if outside[-1] >= len(time) - 1 else f"{time[outside[-1]] + DT:.2f} s"
    print(f"{name:3}: overshoot {overshoot:.3f} m, error at the end {final_error:+.3f} m, "
          f"within 2% of the target for good after: {settled}")

# A few snapshots so the numbers can be compared with the picture.
print("\ntime (s)   " + "   ".join(f"{name:>6}" for name in results))
for t in [0.5, 1, 2, 3, 5, 8, 11]:
    row = "   ".join(f"{results[name][0][int(t / DT)]:6.3f}" for name in results)
    print(f"{t:8}   {row}")

# %%
# Draw the cart's position and the error for the three controllers.
fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
top.axhline(TARGET, color="gray", linestyle="--", linewidth=1, label="target")
for name, (positions, commands) in results.items():
    top.plot(time, positions, label=name)
    bottom.plot(time, TARGET - positions, label=name)
top.set_ylabel("position (m)")
top.set_title("Where the cart is")
top.legend(fontsize=8)
bottom.axhline(0, color="gray", linestyle="--", linewidth=1)
bottom.set_ylim(-0.4, 0.4)
bottom.set_xlabel("time (s)")
bottom.set_ylabel("error = target - position (m)")
bottom.set_title("The error (zoomed in around 0)")
bottom.legend(fontsize=8)
fig.tight_layout()
fig.savefig("pid_control.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: set the I gain of "PI" to 6 (more overshoot?) and the D gain of "PID" to 8
# (does the cart become sluggish?). Then set SLOPE = 0: does the P controller still
# end with an error? Why?
