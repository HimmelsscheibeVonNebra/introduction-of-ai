# From a sound wave to features: telling synthetic vowels apart
# A vowel sound = a buzzing voice (pitch) shaped by the mouth (formants). We build
# synthetic vowels for speakers with low and high pitch, turn each into a
# spectrum, a mel filterbank and MFCC features, and see which features still
# work when the test speakers have a different pitch than the training speakers.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dct
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SR = 8000                        # samples per second
DURATION = 0.3                   # seconds per sound
# The two main resonances (formants, in Hz) of five vowels. The mouth shape sets them.
formants = {"a": (730, 1090), "e": (530, 1840), "i": (270, 2290), "o": (570, 840), "u": (300, 870)}
vowels = list(formants)


# A synthetic vowel: add up the harmonics of the voice (multiples of the pitch).
# The loudness of each harmonic follows the "mouth shape": two bumps at the formants.
def make_vowel(vowel, pitch, rng, noise=0.05):
    t = np.arange(int(DURATION * SR)) / SR
    f1, f2 = formants[vowel]
    wave = np.zeros_like(t)
    for h in range(1, int(3500 / pitch) + 1):
        f = h * pitch
        loudness = np.exp(-0.5 * ((f - f1) / 120) ** 2) + 0.7 * np.exp(-0.5 * ((f - f2) / 200) ** 2) + 0.03
        wave += loudness * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return wave + noise * rng.normal(size=len(t))


rng = np.random.default_rng(0)
sound = make_vowel("a", 120, rng)
print(f"one sound: {len(sound)} numbers = {DURATION} s at {SR} samples per second")
print("first 8 samples:", sound[:8].round(3))

# %%
# Step 1: cut the sound into short frames (25 ms = 200 samples, a new frame every 10 ms),
# fade the frame edges with a Hann window, and take the Fourier transform of each frame.
FRAME, HOP = 200, 80


def log_spectrogram(wave):
    window = np.hanning(FRAME)
    starts = range(0, len(wave) - FRAME + 1, HOP)
    frames = np.stack([wave[i:i + FRAME] * window for i in starts])
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2      # energy at each frequency
    return np.log(power + 1e-8)                           # rows = frames, columns = frequency bins


spec = log_spectrogram(sound)
bin_hz = SR / FRAME
print(f"spectrogram: {spec.shape[0]} frames x {spec.shape[1]} frequency bins ({bin_hz:.0f} Hz per bin)")
average = spec.mean(axis=0)
peaks = [int(b) for b in range(1, len(average) - 1) if average[b] > average[b - 1] and average[b] > average[b + 1] and average[b] > average.max() - 4]
print("strong peaks (Hz):", [round(b * bin_hz) for b in peaks][:8], " <- multiples of the pitch, 120 Hz")

# %%
# Step 2: the mel filterbank. Human hearing treats low frequencies more finely than high
# ones. The mel scale models that: mel = 2595 * log10(1 + hz / 700). We place 20 triangles
# evenly on the mel scale; each triangle adds up the energy of the bins under it.
def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)


def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


def mel_filterbank(n_bands=20, n_bins=FRAME // 2 + 1):
    edges_hz = mel_to_hz(np.linspace(hz_to_mel(100), hz_to_mel(SR / 2), n_bands + 2))
    bin_freqs = np.arange(n_bins) * bin_hz
    bank = np.zeros((n_bands, n_bins))
    for b in range(n_bands):
        left, centre, right = edges_hz[b], edges_hz[b + 1], edges_hz[b + 2]
        rising = (bin_freqs - left) / (centre - left)
        falling = (right - bin_freqs) / (right - centre)
        bank[b] = np.clip(np.minimum(rising, falling), 0, None)     # a triangle
    return bank


bank = mel_filterbank()
edges = mel_to_hz(np.linspace(hz_to_mel(100), hz_to_mel(SR / 2), 22))
print("filterbank:", bank.shape, "(bands x frequency bins); the first band edges in Hz:", edges[:4].round())


# Features of one sound: time-average of (a) the log spectrum, (b) the log mel energies,
# (c) the MFCCs = the first 8 cosine-transform coefficients of the log mel energies.
def features(wave):
    power = np.exp(log_spectrogram(wave))
    log_mel = np.log(power @ bank.T + 1e-8)
    mfcc = dct(log_mel, axis=1, norm="ortho")[:, :8]
    return {"spectrum": log_spectrogram(wave).mean(axis=0), "mel": log_mel.mean(axis=0), "mfcc": mfcc.mean(axis=0)}


# %%
# Step 3: the test. Train on speakers with LOW pitch (100-140 Hz), test on speakers with
# HIGH pitch (200-260 Hz). A good feature set describes the vowel, not the speaker.
# We repeat it with 5 different random sets of speakers and look at the average.
def make_set(pitch_range, per_vowel, rng):
    rows, labels = [], []
    for k, v in enumerate(vowels):
        for _ in range(per_vowel):
            pitch = rng.uniform(*pitch_range)
            rows.append(features(make_vowel(v, pitch, rng)))
            labels.append(k)
    return rows, np.array(labels)


names = ["spectrum", "mel", "mfcc"]
scores = {name: [] for name in names}
for seed in range(5):                                  # 5 different sets of random speakers
    rng = np.random.default_rng(seed)
    train_rows, y_train = make_set((100, 140), 30, rng)
    test_rows, y_test = make_set((200, 260), 30, rng)
    for name in names:
        Xtr = np.stack([r[name] for r in train_rows])
        Xte = np.stack([r[name] for r in test_rows])
        scaler = StandardScaler().fit(Xtr)             # put every feature on the same scale
        clf = LogisticRegression(max_iter=2000).fit(scaler.transform(Xtr), y_train)
        scores[name].append(clf.score(scaler.transform(Xte), y_test))
print(f"{len(y_train)} training sounds and {len(y_test)} test sounds per round")
print("test accuracy on the higher-pitched speakers, 5 rounds:")
for name in names:
    n_numbers = np.stack([r[name] for r in train_rows]).shape[1]
    print(f"{name:>9} ({n_numbers:3d} numbers): mean {np.mean(scores[name]):.3f}, worst {np.min(scores[name]):.3f}, best {np.max(scores[name]):.3f}")

# %%
# Draw the time-averaged log spectrum of /a/ and /i/ at two pitches, and their mel features.
rng = np.random.default_rng(2)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
freqs = np.arange(FRAME // 2 + 1) * bin_hz
for vowel, colour in [("a", "tab:blue"), ("i", "tab:red")]:
    for pitch, style in [(120, "-"), (230, "--")]:
        f = features(make_vowel(vowel, pitch, rng))
        axes[0].plot(freqs, f["spectrum"], style, color=colour, alpha=0.8, label=f"/{vowel}/ pitch {pitch} Hz")
        axes[1].plot(f["mel"], style, color=colour, label=f"/{vowel}/ pitch {pitch} Hz")
axes[0].set_xlabel("frequency (Hz)")
axes[0].set_ylabel("log energy")
axes[0].set_title("spectrum: harmonic combs move with the pitch")
axes[1].set_xlabel("mel band (low to high frequency)")
axes[1].set_title("mel features: the vowel shape stays")
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig("vowel_features.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: train on pitches 100-140 AND 200-260 and test on 150-190. Which features gain most?
# Or raise the noise in make_vowel from 0.05 to 0.5: which feature set changes most?
