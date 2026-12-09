# Where am I? Dead reckoning, a Kalman filter and a particle filter
# A wheeled robot drives two laps of a rounded square in a 10 m x 10 m room. Its wheel odometry
# is noisy, so simply adding up the motions (dead reckoning) drifts further
# and further from the truth. The robot can also measure its range to four
# beacons at known positions in the corners. An extended Kalman filter (EKF)
# and a particle filter combine the two sources -- predict with the motion,
# correct with the measurement -- and stay close to the true path.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
BEACONS = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
DT, STEPS = 0.1, 1040                      # 104 seconds: two laps
ODO_NOISE = np.array([0.05, 0.05])         # std of measured speed (m/s) and turn rate (rad/s)
RANGE_NOISE = 0.3                          # std of each beacon range (m)


def move(pose, v, w):
    x, y, th = pose
    return np.array([x + v * DT * np.cos(th), y + v * DT * np.sin(th), th + w * DT])


def ranges(pose):
    return np.linalg.norm(BEACONS - pose[:2], axis=1)


# %%
# Simulate the truth, the odometry readings and the range measurements.
true = [np.array([2.0, 1.5, 0.0])]
odometry, measurements = [], []
for t in range(STEPS):
    v, w = 0.5, (np.pi / 6 if t % 130 >= 100 else 0.0)   # 10 s straight, 3 s turning 90 degrees
    true.append(move(true[-1], v, w))
    odometry.append((v + rng.normal(0, ODO_NOISE[0]) + 0.01,   # a small bias too: wheels wear
                     w + rng.normal(0, ODO_NOISE[1])))
    measurements.append(ranges(true[-1]) + rng.normal(0, RANGE_NOISE, 4))
true = np.array(true)

# Dead reckoning: trust odometry only.
dr = [true[0].copy()]
for v, w in odometry:
    dr.append(move(dr[-1], v, w))
dr = np.array(dr)

# %%
# Extended Kalman filter: a Gaussian belief (mean mu, covariance P).
mu, P = true[0].copy(), np.diag([0.01, 0.01, 0.01])
Q_motion = np.diag([0.05, 0.05, 0.02]) ** 2
R = np.eye(4) * RANGE_NOISE ** 2
ekf = [mu.copy()]
for (v, w), z in zip(odometry, measurements):
    # predict: move the mean, grow the uncertainty
    th = mu[2]
    F = np.array([[1, 0, -v * DT * np.sin(th)], [0, 1, v * DT * np.cos(th)], [0, 0, 1]])
    mu = move(mu, v, w)
    P = F @ P @ F.T + Q_motion
    # correct: compare predicted and measured ranges
    pred = ranges(mu)
    H = np.zeros((4, 3))
    H[:, :2] = (mu[:2] - BEACONS) / pred[:, None]
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
    mu = mu + K @ (z - pred)
    P = (np.eye(3) - K @ H) @ P
    ekf.append(mu.copy())
ekf = np.array(ekf)

# %%
# Particle filter: the belief is a cloud of 500 guesses.
N = 500
particles = true[0] + rng.normal(0, 0.1, (N, 3))
pf = [particles.mean(0)]
for (v, w), z in zip(odometry, measurements):
    vs = v + rng.normal(0, ODO_NOISE[0] * 2, N)     # each particle moves with its own noise
    ws = w + rng.normal(0, ODO_NOISE[1] * 2, N)
    particles = np.column_stack([particles[:, 0] + vs * DT * np.cos(particles[:, 2]),
                                 particles[:, 1] + vs * DT * np.sin(particles[:, 2]),
                                 particles[:, 2] + ws * DT])
    d = np.linalg.norm(particles[:, None, :2] - BEACONS[None], axis=2)
    logw = -0.5 * (((d - z) / RANGE_NOISE) ** 2).sum(1)  # how well each particle explains z
    weights = np.exp(logw - logw.max())
    weights /= weights.sum()
    pf.append(weights @ particles)
    idx = rng.choice(N, N, p=weights)                 # resample: keep the good guesses
    particles = particles[idx]
pf = np.array(pf)

# %%
def err(path):
    return np.linalg.norm(path[:, :2] - true[:, :2], axis=1)

for name, path in [("dead reckoning", dr), ("Kalman filter (EKF)", ekf), ("particle filter", pf)]:
    e = err(path)
    print(f"{name:20}: mean error {e.mean():.2f} m, final error {e[-1]:.2f} m")
print(f"(each beacon range alone has noise {RANGE_NOISE} m)")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
a.plot(true[:, 0], true[:, 1], "k-", lw=2, label="true path")
a.plot(dr[:, 0], dr[:, 1], "r--", label="dead reckoning")
a.plot(ekf[:, 0], ekf[:, 1], "b-", lw=1, label="Kalman filter")
a.plot(pf[:, 0], pf[:, 1], "g-", lw=1, label="particle filter")
a.scatter(BEACONS[:, 0], BEACONS[:, 1], marker="^", s=80, c="orange", label="beacons")
a.set_aspect("equal"); a.legend(fontsize=8); a.set_title("Paths")
t = np.arange(STEPS + 1) * DT
b.plot(t, err(dr), "r--", label="dead reckoning")
b.plot(t, err(ekf), "b-", label="Kalman filter")
b.plot(t, err(pf), "g-", label="particle filter")
b.set_xlabel("time (s)"); b.set_ylabel("position error (m)"); b.legend(); b.set_title("Error over time")
plt.tight_layout()
plt.savefig("localization.png", dpi=100)
print("saved localization.png")
# notebook-only: plt.show()

# %%
# Dead reckoning has no way to notice its mistakes, so a small bias in the
# wheel speed and a little heading noise add up to over a metre of error
# (the loop it draws is rotated and shifted). Both
# filters use the beacons to pull the estimate back every step, so their
# error stays well below the noise of a single range reading. The EKF keeps
# one Gaussian and linearises the range function; the particle filter makes
# no Gaussian assumption and could even track several hypotheses (useful
# when the robot does not know where it started) at the cost of more
# computation.
# Try: set RANGE_NOISE to 2.0, or keep only one beacon. Which filter copes?
