# P, PI, PID 제어: 목표 따라가기
# 작은 수레가 목표 위치까지 가서 거기에 머물러야 합니다. 일정한 힘(경사면)이
# 수레를 방해합니다. P, PI, PID 세 가지 제어기를 써 보고,
# 각각 무엇을 잘하고 무엇을 못하는지 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# %%
# 제어 결정 한 번을 지어낸 숫자로 손으로 해 봅니다. 제어기는 오차(목표 빼기
# 현재 위치)를 보고 이를 모터 명령으로 바꿉니다.
#   P: 비례 -- 지금의 오차에 비례해서 밉니다
#   I: 적분 -- 과거의 오차를 모두 더합니다. 오래 가는 작은 오차도 알아챕니다
#   D: 미분 -- 오차가 얼마나 빨리 변하는지. 목표를 향해 너무 빨리 달리면 브레이크를 겁니다
kp, ki, kd = 10.0, 2.0, 3.0         # 세 개의 "이득": 각 부분이 얼마나 세게 반응하는가
error = 0.5                         # 목표까지 아직 0.5 m 남았습니다
error_sum = 0.8                     # 과거의 오차를 시간을 곱해 모두 더한 값
error_change = -0.2                 # 오차가 줄고 있습니다. 목표에 다가가는 중입니다
p_part = kp * error
i_part = ki * error_sum
d_part = kd * error_change
print(f"P part = {kp} x {error} = {p_part:.1f}")
print(f"I part = {ki} x {error_sum} = {i_part:.1f}")
print(f"D part = {kd} x {error_change} = {d_part:.1f}")
print(f"motor command = {p_part:.1f} + {i_part:.1f} + ({d_part:.1f}) = {p_part + i_part + d_part:.1f}")

# %%
# 수레입니다. 질량은 1 kg이고 마찰이 속도를 줄이며, 일정한 힘 0.5(경사나 바람)가
# 모터에 맞서 작용합니다. 0.01초마다 속도와 위치를 갱신합니다.
# 물리 시간과 같습니다: 힘 -> 속도 -> 위치.
TARGET = 1.0                        # 수레가 위치 1.0 m에 있기를 원합니다
MASS, FRICTION, SLOPE = 1.0, 2.0, 0.5
DT, T_END = 0.01, 12.0              # 시간 간격과 전체 시간(초)


# T_END초 동안 PID 제어기로 수레를 움직이고, 시간 단계마다의 위치와
# 모터 명령을 돌려줍니다.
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
# P 이득은 같게 두고, I와 D를 하나씩 더한 제어기 세 가지.
controllers = {"P": (10.0, 0.0, 0.0), "PI": (10.0, 2.0, 0.0), "PID": (10.0, 2.0, 3.0)}
time = np.arange(int(T_END / DT)) * DT
results = {name: simulate(*gains) for name, gains in controllers.items()}

for name, (positions, commands) in results.items():
    errors = TARGET - positions
    overshoot = max(0.0, positions.max() - TARGET)           # 목표를 얼마나 지나쳤나요?
    final_error = errors[-100:].mean()                       # 마지막 1초 동안의 평균 오차
    outside = np.flatnonzero(np.abs(errors) > 0.02 * TARGET)  # 목표에서 2% 넘게 벗어난 순간들
    settled = "never" if outside[-1] >= len(time) - 1 else f"{time[outside[-1]] + DT:.2f} s"
    print(f"{name:3}: overshoot {overshoot:.3f} m, error at the end {final_error:+.3f} m, "
          f"within 2% of the target for good after: {settled}")

# 표의 숫자를 그림과 비교할 수 있도록 몇몇 순간의 값을 보여 줍니다.
print("\ntime (s)   " + "   ".join(f"{name:>6}" for name in results))
for t in [0.5, 1, 2, 3, 5, 8, 11]:
    row = "   ".join(f"{results[name][0][int(t / DT)]:6.3f}" for name in results)
    print(f"{t:8}   {row}")

# %%
# 세 제어기에 대해 수레의 위치와 오차를 그립니다.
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
# 해 보기: "PI"의 I 이득을 6으로(오버슈트가 더 커질까요?), "PID"의 D 이득을 8로
# (수레가 굼뜬가요?) 바꿔 보세요. 그다음 SLOPE = 0으로 하면 P 제어기는 여전히
# 오차가 남을까요? 왜 그럴까요?
