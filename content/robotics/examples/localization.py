# Where am I? Dead reckoning, a Kalman filter and a particle filter
# A wheeled robot drives two laps around a 10 m x 10 m room. Its wheel
# readings (odometry) are noisy, so just adding up its moves drifts away from
# the truth. It can also measure its distance to four beacons in the corners.
# Two filters combine both sources -- predict with the wheels, correct with
# the beacons -- and stay close to the true path.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)
BEACONS = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])   # (x, y) of each corner beacon
DT, STEPS = 0.1, 1040                      # a reading every 0.1 s, for 104 s (two laps)
ODO_NOISE = np.array([0.05, 0.05])         # wheel error: speed (m/s) and turning rate (rad/s)
RANGE_NOISE = 0.3                          # error of each beacon distance (m)


# A pose is (x, y, heading). move() drives forward at speed v while turning at
# rate w for one time step: the heading says which way "forward" points.
def move(pose, v, w):
    x, y, heading = pose
    return np.array([x + v * DT * np.cos(heading), y + v * DT * np.sin(heading), heading + w * DT])


# The distance from a position to each of the four beacons (Pythagoras).
def ranges(pose):
    return np.linalg.norm(BEACONS - pose[:2], axis=1)


# %%
# Simulate the truth and what the robot's sensors report.
true = [np.array([2.0, 1.5, 0.0])]         # start at x=2, y=1.5, facing along x
odometry, measurements = [], []
for t in range(STEPS):
    v, w = 0.5, (np.pi / 6 if t % 130 >= 100 else 0.0)   # 10 s straight, then 3 s turning 90 degrees
    true.append(move(true[-1], v, w))
    odometry.append((v + rng.normal(0, ODO_NOISE[0]) + 0.01,   # + 0.01: the wheels also over-count a little
                     w + rng.normal(0, ODO_NOISE[1])))
    measurements.append(ranges(true[-1]) + rng.normal(0, RANGE_NOISE, 4))
true = np.array(true)
speed, turn = odometry[0]
print(f"first wheel reading: speed {speed:.3f} m/s, turning {turn:.3f} rad/s (truth: 0.5 and 0)")
print("first beacon distances, measured:", np.round(measurements[0], 2))
print("first beacon distances, true:    ", np.round(ranges(true[1]), 2))

# Dead reckoning: trust the wheels only.
dr = [true[0].copy()]
for v, w in odometry:
    dr.append(move(dr[-1], v, w))
dr = np.array(dr)

# %%
# Extended Kalman filter (EKF): the 2-D version of kalman_1d.py. The belief is
# a best guess mu = (x, y, heading) and a 3 x 3 table P of uncertainties.
mu, P = true[0].copy(), np.diag([0.01, 0.01, 0.01])
Q_motion = np.diag([0.05, 0.05, 0.02]) ** 2   # how much uncertainty one move adds
R = np.eye(4) * RANGE_NOISE ** 2              # how uncertain each beacon distance is
ekf = [mu.copy()]
for (v, w), z in zip(odometry, measurements):
    # predict: move the guess with the wheels; the uncertainty grows
    heading = mu[2]
    F = np.array([[1, 0, -v * DT * np.sin(heading)], [0, 1, v * DT * np.cos(heading)], [0, 0, 1]])
    mu = move(mu, v, w)
    P = F @ P @ F.T + Q_motion
    # update: compare the distances we expect with the ones we measured
    expected = ranges(mu)
    H = np.zeros((4, 3))
    H[:, :2] = (mu[:2] - BEACONS) / expected[:, None]   # how each distance changes if we move a little
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)        # the trust, now a table instead of one number
    mu = mu + K @ (z - expected)
    P = (np.eye(3) - K @ H) @ P
    ekf.append(mu.copy())
ekf = np.array(ekf)

# %%
# Particle filter: the belief is a cloud of 500 guesses ("particles").
N = 500
particles = true[0] + rng.normal(0, 0.1, (N, 3))
pf = [particles.mean(0)]
for (v, w), z in zip(odometry, measurements):
    # predict: every particle moves with the wheel reading plus its own random error
    vs = v + rng.normal(0, ODO_NOISE[0] * 2, N)
    ws = w + rng.normal(0, ODO_NOISE[1] * 2, N)
    particles = np.column_stack([particles[:, 0] + vs * DT * np.cos(particles[:, 2]),
                                 particles[:, 1] + vs * DT * np.sin(particles[:, 2]),
                                 particles[:, 2] + ws * DT])
    # update: a particle whose beacon distances match the measurement gets a high weight
    d = np.linalg.norm(particles[:, None, :2] - BEACONS[None], axis=2)
    logw = -0.5 * (((d - z) / RANGE_NOISE) ** 2).sum(1)
    weights = np.exp(logw - logw.max())
    weights /= weights.sum()
    pf.append(weights @ particles)                    # the estimate: the weighted average particle
    # resample: draw 500 new particles, favouring the good ones
    idx = rng.choice(N, N, p=weights)
    particles = particles[idx]
pf = np.array(pf)

# %%
# Compare the three estimates with the truth.
def err(path):
    return np.linalg.norm(path[:, :2] - true[:, :2], axis=1)


for name, path in [("dead reckoning", dr), ("Kalman filter (EKF)", ekf), ("particle filter", pf)]:
    e = err(path)
    print(f"{name:20}: mean error {e.mean():.2f} m, final error {e[-1]:.2f} m")
print(f"(each beacon distance alone has an error of about {RANGE_NOISE} m)")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
a.plot(true[:, 0], true[:, 1], "k-", lw=2, label="true path")
a.plot(dr[:, 0], dr[:, 1], "r--", label="dead reckoning")
a.plot(ekf[:, 0], ekf[:, 1], "b-", lw=1, label="Kalman filter")
a.plot(pf[:, 0], pf[:, 1], "g-", lw=1, label="particle filter")
a.scatter(BEACONS[:, 0], BEACONS[:, 1], marker="^", s=80, c="orange", label="beacons")
a.set_aspect("equal")
a.legend(fontsize=8)
a.set_title("Paths")
t = np.arange(STEPS + 1) * DT
b.plot(t, err(dr), "r--", label="dead reckoning")
b.plot(t, err(ekf), "b-", label="Kalman filter")
b.plot(t, err(pf), "g-", label="particle filter")
b.set_xlabel("time (s)")
b.set_ylabel("position error (m)")
b.legend()
b.set_title("Error over time")
fig.tight_layout()
fig.savefig("localization.png", dpi=100)  # script-only

# %%
# Try: set RANGE_NOISE to 2.0, or keep only one beacon. Which filter copes?
# Then start the particles spread over the whole room (the robot does not know
# where it is): can the particle filter still find it?
