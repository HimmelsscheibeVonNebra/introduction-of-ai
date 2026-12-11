# Sound as an image: spectrograms
# Sound is a 1-D signal (air pressure over time), but most audio models first turn it into a 2-D picture, a spectrogram,
# that shows how much energy each frequency has at each moment. We synthesise three kinds of "words" (a rising chirp,
# a falling chirp, a two-note beep), add noise, and try to classify them from spectrograms and from raw samples.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# %%
# The core idea by hand: a tiny "sound" of 8 numbers that repeats exactly 2 times (like a note of 2 wiggles).
# The Fourier transform (np.fft.rfft) asks "how strongly does each repeat-rate occur?"; the answer is
# one number per rate: 0 repeats, 1 repeat, 2 repeats, 3 repeats, 4 repeats.
tiny = np.sin(2 * np.pi * 2 * np.arange(8) / 8)
print("tiny sound:", np.round(tiny, 2) + 0.0)     # + 0.0 only hides a harmless "-0."
power = np.abs(np.fft.rfft(tiny)) ** 2
print("energy at 0, 1, 2, 3, 4 repeats:", np.round(power, 2))

# %%
# Now a real recipe for sounds. 8000 samples per second, half a second long.
# The pitch (frequency) of each sound changes over time; sin(phase) turns that pitch into a wiggling signal.
SR = 8000
rng = np.random.default_rng(0)
t = np.arange(int(0.5 * SR)) / SR


def make_sound(kind, noise=0.8):
    f0 = rng.uniform(300, 500)                 # each sound gets a slightly different starting pitch
    if kind == 0:                              # rising chirp
        freq = f0 + 1200 * t / t[-1]
    elif kind == 1:                            # falling chirp
        freq = f0 + 1200 * (1 - t / t[-1])
    else:                                      # two-note beep: low note first half, high note second half
        freq = np.where(t < t[-1] / 2, f0 + 300, f0 + 1100)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    wave = np.sin(phase) + 0.3 * np.sin(2 * phase)      # a little harmonic, like a real voice has
    return wave + noise * rng.normal(size=len(t))       # plus random noise


# %%
# The spectrogram: cut the sound into short overlapping windows of 256 samples (sliding by 128), fade the window edges,
# run the Fourier transform of each window (as in the tiny example), and stack the results side by side.
def spectrogram(wave, frame=256, hop=128):
    window = np.hanning(frame)
    frames = np.stack([wave[i:i + frame] * window for i in range(0, len(wave) - frame, hop)])
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.log(power + 1e-6).T               # log scale, rows = frequency bins, columns = time frames


s = spectrogram(make_sound(0))
print(f"waveform: {len(t)} samples -> spectrogram: {s.shape[0]} frequency bins x {s.shape[1]} time frames")
print(f"frequency resolution {SR / 256:.1f} Hz per bin, time resolution {128 / SR * 1000:.0f} ms per frame")

# %%
# Make 600 sounds of random kinds, and train a very simple classifier (logistic regression) on the spectrograms
# and, for comparison, on the raw samples. We hold out 30% of the sounds for testing.
kinds = rng.integers(0, 3, 600)
waves = np.stack([make_sound(k) for k in kinds])
specs = np.stack([spectrogram(w) for w in waves])
X_tr, X_te, y_tr, y_te, w_tr, w_te = train_test_split(
    specs.reshape(len(specs), -1), kinds, waves, test_size=0.3, random_state=0)

clf = LogisticRegression(max_iter=2000).fit(X_tr, y_tr)
print(f"\nlogistic regression on spectrograms: test accuracy {clf.score(X_te, y_te):.3f}")
raw = LogisticRegression(max_iter=2000).fit(w_tr, y_tr)
print(f"logistic regression on raw waveforms:  test accuracy {raw.score(w_te, y_te):.3f}")

# %%
# Draw one sound of each kind: the first 50 ms of the waveform (top) and the whole spectrogram (bottom).
names = ["rising chirp", "falling chirp", "two-note beep"]
fig, axes = plt.subplots(2, 3, figsize=(10, 4.5))
for k in range(3):
    w = make_sound(k)
    axes[0, k].plot(t[:400] * 1000, w[:400], linewidth=0.6)
    axes[0, k].set_title(names[k])
    axes[0, k].set_xlabel("ms")
    axes[1, k].imshow(spectrogram(w), origin="lower", aspect="auto", cmap="magma",
                      extent=[0, 500, 0, SR / 2])
    axes[1, k].set_xlabel("ms")
    axes[1, k].set_ylabel("Hz")
fig.tight_layout()
fig.savefig("spectrograms.png", dpi=100)  # script-only
print("saved spectrograms.png")
# notebook-only: plt.show()

# %%
# In the waveform the three sounds look like the same noisy wiggle; in the spectrogram each has an obvious shape.
# The raw samples do much worse because every sound has a slightly different pitch, so individual samples do not line up
# from one example to the next, while the spectrogram's energy pattern hardly moves.
# Try: raise the noise to 2.0 (the noise=0.8 in make_sound). Which representation gets worse first?
