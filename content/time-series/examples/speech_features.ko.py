# 소리 파형에서 특징으로: 가상의 모음 구별하기
# 모음 소리 = 입 모양(포먼트)이 다듬은 울리는 목소리(음높이)입니다. 음높이가 낮은
# 화자와 높은 화자의 가상 모음을 만들고, 각각을 스펙트럼, 멜 필터뱅크, MFCC
# 특징으로 바꿔서, 시험 화자의 음높이가 학습 화자와 달라도 어떤 특징이
# 여전히 통하는지 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dct
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SR = 8000                        # 초당 표본 수
DURATION = 0.3                   # 소리 하나의 길이(초)
# 모음 다섯 개의 주된 공명 둘(포먼트, Hz). 입 모양이 정합니다.
formants = {"a": (730, 1090), "e": (530, 1840), "i": (270, 2290), "o": (570, 840), "u": (300, 870)}
vowels = list(formants)


# 가상의 모음: 목소리의 배음(음높이의 배수)들을 더합니다.
# 배음마다의 크기는 "입 모양"을 따릅니다. 포먼트에 볼록한 곳이 둘 있습니다.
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
# 1단계: 소리를 짧은 구간(25 ms = 200개 표본, 10 ms마다 새 구간)으로 자르고,
# 한(Hann) 창으로 구간 가장자리를 서서히 줄인 다음, 구간마다 푸리에 변환을 합니다.
FRAME, HOP = 200, 80


def log_spectrogram(wave):
    window = np.hanning(FRAME)
    starts = range(0, len(wave) - FRAME + 1, HOP)
    frames = np.stack([wave[i:i + FRAME] * window for i in starts])
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2      # 주파수마다의 에너지
    return np.log(power + 1e-8)                           # 행 = 구간, 열 = 주파수 칸


spec = log_spectrogram(sound)
bin_hz = SR / FRAME
print(f"spectrogram: {spec.shape[0]} frames x {spec.shape[1]} frequency bins ({bin_hz:.0f} Hz per bin)")
average = spec.mean(axis=0)
peaks = [int(b) for b in range(1, len(average) - 1) if average[b] > average[b - 1] and average[b] > average[b + 1] and average[b] > average.max() - 4]
print("strong peaks (Hz):", [round(b * bin_hz) for b in peaks][:8], " <- multiples of the pitch, 120 Hz")

# %%
# 2단계: 멜 필터뱅크. 사람의 귀는 낮은 주파수를 높은 주파수보다 더 섬세하게
# 구별합니다. 멜 척도가 이를 본뜹니다: mel = 2595 * log10(1 + hz / 700). 멜 척도에서
# 삼각형 20개를 고르게 놓고, 삼각형마다 그 아래 칸들의 에너지를 더합니다.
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
        bank[b] = np.clip(np.minimum(rising, falling), 0, None)     # 삼각형
    return bank


bank = mel_filterbank()
edges = mel_to_hz(np.linspace(hz_to_mel(100), hz_to_mel(SR / 2), 22))
print("filterbank:", bank.shape, "(bands x frequency bins); the first band edges in Hz:", edges[:4].round())


# 소리 하나의 특징: (a) 로그 스펙트럼, (b) 로그 멜 에너지, (c) MFCC(로그 멜 에너지의
# 코사인 변환 계수 중 처음 8개)의 시간 평균.
def features(wave):
    power = np.exp(log_spectrogram(wave))
    log_mel = np.log(power @ bank.T + 1e-8)
    mfcc = dct(log_mel, axis=1, norm="ortho")[:, :8]
    return {"spectrum": log_spectrogram(wave).mean(axis=0), "mel": log_mel.mean(axis=0), "mfcc": mfcc.mean(axis=0)}


# %%
# 3단계: 시험. 음높이가 낮은 화자(100-140 Hz)로 학습하고, 음높이가 높은 화자
# (200-260 Hz)로 시험합니다. 좋은 특징은 화자가 아니라 모음을 나타냅니다.
# 화자를 무작위로 뽑는 방식을 5번 바꿔 되풀이하고 평균을 봅니다.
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
for seed in range(5):                                  # 무작위 화자 묶음 5가지
    rng = np.random.default_rng(seed)
    train_rows, y_train = make_set((100, 140), 30, rng)
    test_rows, y_test = make_set((200, 260), 30, rng)
    for name in names:
        Xtr = np.stack([r[name] for r in train_rows])
        Xte = np.stack([r[name] for r in test_rows])
        scaler = StandardScaler().fit(Xtr)             # 모든 특징의 크기를 같게 맞춥니다
        clf = LogisticRegression(max_iter=2000).fit(scaler.transform(Xtr), y_train)
        scores[name].append(clf.score(scaler.transform(Xte), y_test))
print(f"{len(y_train)} training sounds and {len(y_test)} test sounds per round")
print("test accuracy on the higher-pitched speakers, 5 rounds:")
for name in names:
    n_numbers = np.stack([r[name] for r in train_rows]).shape[1]
    print(f"{name:>9} ({n_numbers:3d} numbers): mean {np.mean(scores[name]):.3f}, worst {np.min(scores[name]):.3f}, best {np.max(scores[name]):.3f}")

# %%
# 두 가지 음높이의 /a/와 /i/에 대해 시간 평균 로그 스펙트럼과 멜 특징을 그립니다.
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
# 해 보기: 음높이 100-140과 200-260으로 학습하고 150-190으로 시험해 보세요. 어떤 특징이
# 가장 좋아지나요? 또는 make_vowel의 잡음을 0.05에서 0.5로 올려 보세요. 어느 특징이 가장 크게 변하나요?
