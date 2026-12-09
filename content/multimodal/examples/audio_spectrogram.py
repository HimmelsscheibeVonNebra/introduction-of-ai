# Sound as an image: spectrograms
# Audio is a 1-D signal (air pressure over time), but most audio models first
# turn it into a 2-D picture: a spectrogram, showing how much energy each
# frequency has at each moment. Speech recognisers and audio-language models
# work on (log-mel) spectrograms, so audio can reuse image and sequence
# models. We synthesise three kinds of "words" -- rising chirp, falling
# chirp, two-note beep -- add noise, and classify them from spectrograms.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SR = 8000                                     # samples per second
rng = np.random.default_rng(0)
t = np.arange(int(0.5 * SR)) / SR             # half a second


def make_sound(kind, noise=0.8):
    f0 = rng.uniform(300, 500)
    if kind == 0:                             # rising chirp
        freq = f0 + 1200 * t / t[-1]
    elif kind == 1:                           # falling chirp
        freq = f0 + 1200 * (1 - t / t[-1])
    else:                                     # two-note beep
        freq = np.where(t < t[-1] / 2, f0 + 300, f0 + 1100)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    wave = np.sin(phase) + 0.3 * np.sin(2 * phase)          # a little harmonic
    return wave + noise * rng.normal(size=len(t))


def spectrogram(wave, frame=256, hop=128):
    """Short-time Fourier transform: FFT of overlapping windowed frames."""
    window = np.hanning(frame)
    frames = np.stack([wave[i:i + frame] * window for i in range(0, len(wave) - frame, hop)])
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.log(power + 1e-6).T             # (frequency bins, time frames), log scale


s = spectrogram(make_sound(0))
print(f"waveform: {len(t)} samples -> spectrogram: {s.shape[0]} frequency bins x {s.shape[1]} time frames")
print(f"frequency resolution {SR / 256:.1f} Hz per bin, time resolution {128 / SR * 1000:.0f} ms per frame")

# %%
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
names = ["rising chirp", "falling chirp", "two-note beep"]
fig, axes = plt.subplots(2, 3, figsize=(10, 4.5))
for k in range(3):
    w = make_sound(k)
    axes[0, k].plot(t[:400] * 1000, w[:400], linewidth=0.6)
    axes[0, k].set_title(names[k]); axes[0, k].set_xlabel("ms")
    axes[1, k].imshow(spectrogram(w), origin="lower", aspect="auto", cmap="magma",
                      extent=[0, 500, 0, SR / 2])
    axes[1, k].set_xlabel("ms"); axes[1, k].set_ylabel("Hz")
fig.tight_layout()
fig.savefig("spectrograms.png", dpi=100)
print("saved spectrograms.png")
# notebook-only: plt.show()

# %%
# In the waveform the three sounds look like the same noisy wiggle; in the
# spectrogram each has an obvious shape, and even a linear classifier
# separates them. The raw waveform does much worse because every sound has a
# slightly different pitch: after a few cycles the individual samples no
# longer line up from one example to the next, while the spectrogram's
# energy pattern barely moves. Try: raise the noise to 2.0, or
# make the chirps shorter. Which representation degrades first?
