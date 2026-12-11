# A robot in a corridor: blending two guesses
# A robot drives along a straight corridor. It has two ways to know where it is:
# adding up how far its wheels say it moved (smooth, but it slowly drifts) and a
# distance sensor (it never drifts, but every reading jumps around). A Kalman
# filter blends the two, trusting each one according to how uncertain it is.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(1)   # fixed seed: the same "random" numbers on every run

STEPS = 50             # the robot drives 50 steps of about 1 m
FLOOR_NOISE = 0.05     # real steps differ a little (uneven floor): about 5 cm
WHEEL_NOISE = 0.05     # the wheel counter is off by about 5 cm on each step...
WHEEL_BIAS = 0.03      # ...and always counts 3 cm too much (a worn wheel)
SENSOR_NOISE = 0.5     # each distance reading is off by about 50 cm

# %%
# Simulate the world. The robot never sees true_pos; it only gets the two
# streams of readings: what the wheels report and what the sensor reads.
true_pos = []
wheels = []    # distance moved in each step, according to the wheels
sensor = []    # position read by the distance sensor after each step
position = 0.0
for step in range(STEPS):
    real_step = 1.0 + rng.normal(0, FLOOR_NOISE)
    position = position + real_step
    true_pos.append(position)
    wheels.append(real_step + WHEEL_BIAS + rng.normal(0, WHEEL_NOISE))
    sensor.append(position + rng.normal(0, SENSOR_NOISE))

# Guess 1, dead reckoning: just add up the wheel readings.
dead_reckoning = np.cumsum(wheels)

# %%
# Guess 2, the Kalman filter. It keeps two numbers: its best estimate of the
# position, and how uncertain that estimate is (the "variance", the square of
# the typical error). Each step has two parts:
#   predict: move by what the wheels say; the uncertainty grows
#   update:  blend in the sensor reading; the uncertainty shrinks
MOVE_SIGMA = 0.1       # how much we think one wheel reading can be off (m)
estimate, variance = 0.0, 0.0   # the robot knows exactly where it starts
kalman, kalman_sigma = [], []

print("step  wheels  predicted (±)  sensor  trust K  estimate (±)   true")
for step in range(STEPS):
    # predict
    predicted = estimate + wheels[step]
    predicted_var = variance + MOVE_SIGMA ** 2
    # update: K is how much we trust the sensor this time (0 = not at all, 1 = fully)
    K = predicted_var / (predicted_var + SENSOR_NOISE ** 2)
    estimate = predicted + K * (sensor[step] - predicted)
    variance = (1 - K) * predicted_var
    kalman.append(estimate)
    kalman_sigma.append(np.sqrt(variance))
    if step < 5 or step == STEPS - 1:
        print(f"{step + 1:>4}  {wheels[step]:6.2f}  {predicted:6.2f} ({np.sqrt(predicted_var):.2f})"
              f"  {sensor[step]:6.2f}  {K:7.2f}  {estimate:6.2f} ({np.sqrt(variance):.2f})  {true_pos[step]:6.2f}")
    elif step == 5:
        print("   …")

# %%
# How far off is each guess, on average and at the end?
true_pos = np.array(true_pos)
for name, guess in [("dead reckoning", dead_reckoning), ("sensor alone", np.array(sensor)),
                    ("Kalman filter", np.array(kalman))]:
    error = np.abs(guess - true_pos)
    print(f"{name:15} mean error {error.mean():.2f} m, final error {error[-1]:.2f} m")

# %%
# Draw the guesses. Top: a close-up of the last 15 steps (over 50 m the lines
# would lie on top of each other). Bottom: the error of each guess, step by step.
steps = np.arange(1, STEPS + 1)
kalman = np.array(kalman)
kalman_sigma = np.array(kalman_sigma)
last = steps > STEPS - 15
fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6.5))
top.plot(steps[last], true_pos[last], "k-", lw=2, label="true position")
top.plot(steps[last], np.array(sensor)[last], "o", color="tab:orange", label="sensor readings")
top.plot(steps[last], dead_reckoning[last], "r--", label="dead reckoning (wheels only)")
top.plot(steps[last], kalman[last], "b-", label="Kalman filter")
top.fill_between(steps[last], (kalman - kalman_sigma)[last], (kalman + kalman_sigma)[last],
                 color="tab:blue", alpha=0.15, label="Kalman ± its uncertainty")
top.set_ylabel("position (m)")
top.set_title("Close-up of the last 15 steps")
top.legend(fontsize=8)
bottom.plot(steps, np.abs(np.array(sensor) - true_pos), ".", color="tab:orange", label="sensor alone")
bottom.plot(steps, np.abs(dead_reckoning - true_pos), "r--", label="dead reckoning")
bottom.plot(steps, np.abs(kalman - true_pos), "b-", label="Kalman filter")
bottom.set_xlabel("step")
bottom.set_ylabel("error (m)")
bottom.set_title("How far off each guess is")
bottom.legend(fontsize=8)
fig.tight_layout()
fig.savefig("kalman_1d.png", dpi=100)  # script-only

# %%
# Try: set SENSOR_NOISE to 0.1 (a very good sensor) or to 2.0 (a bad one) and
# watch the trust K. Then set WHEEL_BIAS to 0: which guess improves the most?
