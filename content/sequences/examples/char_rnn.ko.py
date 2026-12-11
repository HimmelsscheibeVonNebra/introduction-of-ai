# NumPy로 만드는 문자 단위 RNN 언어 모델
# 신경망이 글을 한 글자씩 읽으면서 은닉 상태 h를 기억으로 간직하고 다음 글자를
# 예측합니다. 학습에는 시간에 따른 역전파(BPTT)를 씁니다. 짧은 글 구간에 걸쳐
# 신경망을 펼치고 모든 단계를 거슬러 가며 연쇄 법칙을 적용합니다.
# 그런 다음 신경망이 글을 쓰게 합니다.

# %%
import numpy as np

# 아주 작은 학습용 글입니다. 신경망이 되풀이해서 볼 수 있게 4번 반복합니다.
text = (
    "the agent sees the world. the agent acts in the world. "
    "the world changes and the agent sees it again. "
    "a good agent learns from what it sees and acts a little better each time. "
) * 4

# 어휘는 서로 다른 글자의 목록입니다. 글자마다 번호를 하나씩 붙입니다.
chars = sorted(set(text))
V = len(chars)
index_of = {c: i for i, c in enumerate(chars)}      # 사전: 글자 -> 번호
data = np.array([index_of[c] for c in text])        # 글 전체를 숫자로
print(f"{len(text)} characters, vocabulary of {V}: {''.join(chars)!r}")
print("the first 10 characters as numbers:", data[:10])

# %%
# 원-핫 코드: 글자 하나를 V개 숫자의 목록으로 바꿉니다. 자기 자리만 1이고 나머지는
# 0입니다. 숫자만 읽는 신경망에 글자를 건네는 방법입니다.
one_hot_t = np.zeros(V)
one_hot_t[index_of["t"]] = 1
print("one-hot code of 't':", one_hot_t.astype(int))

# 크기와 처음 가중치. H는 기억(은닉 상태)의 크기입니다.
H, T, lr = 64, 25, 0.1           # 기억 크기, 구간당 단계 수, 학습률
rng = np.random.default_rng(0)   # 시드를 고정한 난수 생성기
W_xh = rng.normal(0, 0.01, (H, V))   # 입력 -> 기억
W_hh = rng.normal(0, 0.01, (H, H))   # 이전 기억 -> 새 기억
W_hy = rng.normal(0, 0.01, (V, H))   # 기억 -> 다음 글자의 점수
b_h = np.zeros(H)
b_y = np.zeros(V)


# %%
# 점수 목록을 합이 1인 확률로 바꿉니다(소프트맥스).
def softmax(scores):
    e = np.exp(scores - scores.max())
    return e / e.sum()


# 글 한 구간에 대해 순전파를 하고, 그 구간을 거슬러 BPTT를 합니다.
# inputs와 targets는 글자 번호의 목록입니다. 단계마다 정답은 바로 다음에
# 오는 글자입니다. h_prev는 앞에서 이어받은 기억입니다.
def forward_backward(inputs, targets, h_prev):
    xs, hs, ps = {}, {-1: h_prev}, {}
    loss = 0.0
    # 시간 순서대로: 글자를 하나씩 읽습니다.
    for t in range(len(inputs)):
        xs[t] = np.zeros(V)
        xs[t][inputs[t]] = 1                                       # 원-핫 입력
        hs[t] = np.tanh(W_xh @ xs[t] + W_hh @ hs[t - 1] + b_h)     # 새 기억
        ps[t] = softmax(W_hy @ hs[t] + b_y)                        # 다음 글자의 확률
        loss -= np.log(ps[t][targets[t]])                          # 비용: -log(정답에 준 확률)
    # 시간을 거슬러: 마지막 단계에서 시작해 첫 단계까지 되돌아갑니다.
    dW_xh, dW_hh, dW_hy = np.zeros_like(W_xh), np.zeros_like(W_hh), np.zeros_like(W_hy)
    db_h, db_y = np.zeros_like(b_h), np.zeros_like(b_y)
    dh_next = np.zeros(H)               # 나중 단계에서 넘어오는 기울기
    for t in reversed(range(len(inputs))):
        dy = ps[t].copy()
        dy[targets[t]] -= 1             # 점수에 대한 손실의 기울기
        dW_hy += np.outer(dy, hs[t])
        db_y += dy
        dh = W_hy.T @ dy + dh_next      # 기억은 이번 출력과 나중 단계들에 모두 영향을 줍니다
        d_raw = (1 - hs[t] ** 2) * dh   # tanh를 거쳐서
        db_h += d_raw
        dW_xh += np.outer(d_raw, xs[t])
        dW_hh += np.outer(d_raw, hs[t - 1])
        dh_next = W_hh.T @ d_raw        # 기울기를 앞 단계로 넘깁니다
    grads = [dW_xh, dW_hh, dW_hy, db_h, db_y]
    for g in grads:
        np.clip(g, -5, 5, out=g)        # 기울기 클리핑: 너무 큰 기울기를 잘라 냅니다
    return loss / len(inputs), grads, hs[len(inputs) - 1]


# 새 글 쓰기: 글자 하나에서 시작해, 예측한 확률에 따라 다음 글자를 무작위로
# 고르고, 그것을 다시 입력으로 넣기를 되풀이합니다.
def sample(first, n, temperature=1.0):
    h = np.zeros(H)
    x = np.zeros(V)
    x[index_of[first]] = 1
    out = first
    for _ in range(n):
        h = np.tanh(W_xh @ x + W_hh @ h + b_h)
        p = softmax((W_hy @ h + b_y) / temperature)    # 낮은 온도 = 안전하게
        i = rng.choice(V, p=p)
        x = np.zeros(V)
        x[i] = 1
        out += chars[i]
    return out


# %%
# 학습 전: 신경망은 무엇을 예측할까요? 가중치가 작은 무작위 값이면 모든 글자의
# 확률이 거의 같습니다. 1/19입니다.
p0 = softmax(W_hy @ np.tanh(W_xh @ one_hot_t + b_h) + b_y)
print(f"before training: largest probability {p0.max():.3f}, smallest {p0.min():.3f}  (equal guessing would be 1/{V} = {1 / V:.3f})")

# %%
# 학습. 글을 T글자씩 구간으로 나누어 훑습니다. AdaGrad는 가중치마다 자기만의
# 걸음 크기를 줍니다. 과거 기울기가 컸던 가중치는 더 작게 움직입니다.
params = [W_xh, W_hh, W_hy, b_h, b_y]
memory = [np.zeros_like(p) for p in params]
h = np.zeros(H)
pos = 0
for step in range(1, 3001):
    if pos + T + 1 >= len(data):
        pos, h = 0, np.zeros(H)               # 글의 끝에 도달: 처음부터 다시
    loss, grads, h = forward_backward(data[pos:pos + T], data[pos + 1:pos + T + 1], h)
    for p, g, m in zip(params, grads, memory):
        m += g * g
        p -= lr * g / np.sqrt(m + 1e-8)       # 가중치 갱신
    pos += T
    if step in (1, 300, 1000, 3000):
        print(f"\nstep {step}, loss per character {loss:.3f}")
        print("  sample:", repr(sample("t", 70, temperature=0.7)))

# %%
# 우연 수준: V개 글자 중에서 똑같은 확률로 찍으면 글자당 ln(V)의 비용이 듭니다.
print(f"\nchance level: ln({V}) = {np.log(V):.2f} nats per character")

# %%
# 학습된 같은 신경망을 세 가지 온도로 써 봅니다.
for temperature in (0.2, 1.0, 2.0):
    print(f"temperature {temperature}: {sample('t', 60, temperature)!r}")

# %%
# 해 보기: H를 8(훨씬 작은 기억)로 바꾸고 처음부터 다시 실행해 보세요.
# 손실과 샘플은 어떻게 되나요? 그다음 위의 온도를 3.0으로 바꿔 보세요.
