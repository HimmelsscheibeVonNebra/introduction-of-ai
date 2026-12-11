# 그림이 된 소리: 스펙트로그램
# 소리는 1차원 신호(시간에 따른 공기 압력)이지만, 대부분의 오디오 모델은 먼저 이를 2차원 그림인 스펙트로그램으로 바꿉니다.
# 스펙트로그램은 각 순간에 각 주파수에 에너지가 얼마나 있는지 보여 줍니다. 세 종류의 "단어"(올라가는 칩, 내려가는 칩,
# 두 음 삑 소리)를 합성하고 잡음을 더한 다음, 스펙트로그램과 원래 샘플로 분류해 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# %%
# 핵심 아이디어를 손으로: 숫자 8개짜리 작은 "소리"가 정확히 2번 반복됩니다(2번 출렁이는 음처럼).
# 푸리에 변환(np.fft.rfft)은 "각 반복 속도가 얼마나 세게 들어 있나?"를 묻습니다.
# 답은 반복 속도마다 숫자 하나입니다: 0번 반복, 1번, 2번, 3번, 4번.
tiny = np.sin(2 * np.pi * 2 * np.arange(8) / 8)
print("tiny sound:", np.round(tiny, 2) + 0.0)     # + 0.0 only hides a harmless "-0."
power = np.abs(np.fft.rfft(tiny)) ** 2
print("energy at 0, 1, 2, 3, 4 repeats:", np.round(power, 2))

# %%
# 이제 진짜 소리 만드는 법. 초당 샘플 8000개, 길이 0.5초.
# 각 소리의 음높이(주파수)는 시간에 따라 변하고, sin(phase)가 그 음높이를 출렁이는 신호로 바꿉니다.
SR = 8000
rng = np.random.default_rng(0)
t = np.arange(int(0.5 * SR)) / SR


def make_sound(kind, noise=0.8):
    f0 = rng.uniform(300, 500)                 # 소리마다 시작 음높이가 조금씩 다릅니다
    if kind == 0:                              # 올라가는 칩
        freq = f0 + 1200 * t / t[-1]
    elif kind == 1:                            # 내려가는 칩
        freq = f0 + 1200 * (1 - t / t[-1])
    else:                                      # 두 음 삑 소리: 앞 절반은 낮은 음, 뒤 절반은 높은 음
        freq = np.where(t < t[-1] / 2, f0 + 300, f0 + 1100)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    wave = np.sin(phase) + 0.3 * np.sin(2 * phase)      # 실제 목소리처럼 약간의 배음
    return wave + noise * rng.normal(size=len(t))       # 그리고 무작위 잡음


# %%
# 스펙트로그램: 소리를 256샘플짜리 짧은 창으로 겹치게(128씩 밀며) 자르고, 창의 가장자리를 서서히 줄인 다음,
# 창마다 푸리에 변환(작은 예제와 같습니다)을 하고, 결과를 옆으로 쌓습니다.
def spectrogram(wave, frame=256, hop=128):
    window = np.hanning(frame)
    frames = np.stack([wave[i:i + frame] * window for i in range(0, len(wave) - frame, hop)])
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.log(power + 1e-6).T               # 로그 척도, 행 = 주파수 칸, 열 = 시간 틀


s = spectrogram(make_sound(0))
print(f"waveform: {len(t)} samples -> spectrogram: {s.shape[0]} frequency bins x {s.shape[1]} time frames")
print(f"frequency resolution {SR / 256:.1f} Hz per bin, time resolution {128 / SR * 1000:.0f} ms per frame")

# %%
# 무작위 종류의 소리 600개를 만들고, 아주 단순한 분류기(로지스틱 회귀)를 스펙트로그램으로 학습합니다.
# 비교를 위해 원래 샘플로도 학습합니다. 소리의 30%는 시험용으로 따로 둡니다.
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
# 종류마다 소리 하나씩 그립니다: 파형의 처음 50ms(위)와 전체 스펙트로그램(아래).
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
# 해 보기: 잡음을 2.0으로 올려 보세요(make_sound의 noise=0.8). 어느 표현이 먼저 나빠질까요?
# 파형에서는 세 소리가 같은 지저분한 출렁임으로 보이지만, 스펙트로그램에서는 저마다 뚜렷한 모양이 있습니다.
# 소리마다 음높이가 조금씩 달라서 원래 샘플은 예제끼리 개별 샘플이 맞아떨어지지 않아 훨씬 못합니다.
# 반면 스펙트로그램의 에너지 모양은 거의 움직이지 않습니다.
