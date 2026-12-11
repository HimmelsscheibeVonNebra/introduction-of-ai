# 오케스트레이터, 작업자 셋, 공유 블랙보드 -- 그리고 추적
# 멀티 에이전트 시스템은 역할이 다른 에이전트들에게 일을 나눕니다. 여기서는 오케스트레이터가
# "주제 세 개의 학습 가이드 만들기"를 하위 과제로 쪼개어 조사자, 작성자, 검토자에게 맡기고,
# 중간 결과를 모두 공유 블랙보드에 둡니다. 작업자는 각각 LLM 기반 에이전트의 대역인 작은 대본
# 함수여서 실행할 때마다 결과가 같습니다.
# 오케스트레이터는 책임을 집니다. 결과를 쓰기 전에 모두 확인하고, 추적(trace)은
# 누가, 언제, 얼마의 비용으로 무엇을 했는지 기록합니다.

# %%
# 조사자가 읽는 "자료실": 주제 세 개마다 사실 몇 가지가 들어 있습니다.
# 딕셔너리가 주제 이름마다 문장 목록을 짝지어 둡니다.
SOURCES = {
    "search": ["BFS expands the shallowest node first.", "UCS expands the cheapest node first.",
               "A* adds a heuristic h to the path cost g."],
    "probability": ["Bayes' rule reverses a conditional probability.", "Base rates matter."],
    "attention": ["Attention averages values weighted by query-key similarity.",
                  "A causal mask hides future tokens.", "Scores are divided by sqrt(d_k)."],
}

# %%
# 블랙보드: 에이전트들이 결과를 남기는 공유 게시판입니다.
# board_data는 항목마다 현재 값을, board_version은 항목마다 몇 번 쓰였는지를 셉니다.
# 쓰려는 에이전트는 자기가 읽은 버전을 말해야 합니다. 그 사이에 누가 썼다면
# 버전이 달라서 쓰기는 충돌로 거부됩니다.
board_data = {}
board_version = {}


def board_read(key):
    return board_data.get(key), board_version.get(key, 0)


def board_write(key, value, author, expected_version):
    if board_version.get(key, 0) != expected_version:
        raise RuntimeError(f"conflict on {key!r}: {author} wrote from an old version")
    board_data[key] = value
    board_version[key] = expected_version + 1


# 블랙보드만 따로 시험해 봅니다. 작성자 둘이 같은 항목의 0번 버전을 읽었습니다.
# 먼저 쓴 쪽이 이기고, 나중 쪽은 그 내용을 말없이 지워 버리게 되므로 거부됩니다.
_, v = board_read("demo")
board_write("demo", "edited by writer A", "writer A", v)
try:
    board_write("demo", "edited by writer B", "writer B", v)
except RuntimeError as err:
    print("blackboard:", err)

# %%
# 추적: "스팬"의 목록입니다. 스팬 하나는 어느 에이전트가 어떤 과제를 가상의 시계로 언제 시작해
# 언제 끝냈는지, 토큰이 몇 개 들었는지, 잘 되었는지를 기록합니다. 여기서는 모든 일이 한 단계씩
# 실행되므로 다음 스팬은 앞 스팬이 끝날 때 시작합니다.
spans = []


def add_span(agent, task, duration, tokens, status="ok"):
    start = spans[-1]["end"] if spans else 0
    spans.append({"agent": agent, "task": task, "start": start,
                  "end": start + duration, "tokens": tokens, "status": status})


# %%
# 작업자 셋. "토큰" 수는 LLM 사용량을 흉내 낸 지어낸 비용입니다.
# 조사자는 주제의 사실들을 보드에 옮겨 적습니다.
def researcher(topic):
    facts = SOURCES[topic]
    _, v = board_read(f"notes/{topic}")
    board_write(f"notes/{topic}", facts, "researcher", v)
    add_span("researcher", f"research {topic}", duration=3, tokens=400 * len(facts))


# 작성자는 사실들을 초안으로 만듭니다. "attention"의 첫 시도에서는 부주의하게
# 문장 하나를 빼먹어서, 검토자가 잡아낼 거리가 생깁니다.
def writer(topic, attempt):
    facts, _ = board_read(f"notes/{topic}")
    _, v = board_read(f"draft/{topic}")
    text = " ".join(facts)
    if topic == "attention" and attempt == 1:
        text = text.replace(" A causal mask hides future tokens.", "")
    board_write(f"draft/{topic}", text, "writer", v)
    add_span("writer", f"write {topic} (try {attempt})", duration=4, tokens=600)


# 검토자는 초안을 사실들과 견주어 빠진 사실을 모두 알려 줍니다.
def reviewer(topic):
    facts, _ = board_read(f"notes/{topic}")
    draft, _ = board_read(f"draft/{topic}")
    missing = [f for f in facts if f not in draft]
    status = "ok" if not missing else "rejected"
    add_span("reviewer", f"review {topic}", duration=2, tokens=300, status=status)
    return missing


# %%
# 오케스트레이터: 주제마다 조사를 맡기고, 작성자가 최대 세 번까지 쓰게 하고,
# 검토자가 빠진 것이 없다고 할 때에만 초안을 받아들입니다.
for topic in SOURCES:
    researcher(topic)
    for attempt in (1, 2, 3):
        writer(topic, attempt)
        missing = reviewer(topic)
        if not missing:
            break
        print(f"reviewer rejected {topic!r}, attempt {attempt}: missing {missing}")

# 받아들인 초안들로 학습 가이드를 조립합니다.
guide = "\n".join(f"## {t}\n{board_read(f'draft/{t}')[0]}" for t in SOURCES)
print("\nstudy guide:\n" + guide)

# %%
# 추적을 출력합니다. 스팬마다 한 줄이고, 막대가 가상 시계에서 언제 실행되었는지 보여 줍니다.
print("\ntrace (simulated time units):")
for s in spans:
    bar = " " * s["start"] + "#" * (s["end"] - s["start"])
    print(f"  {s['agent']:10} {s['task']:26} {s['status']:8} |{bar}")

# %%
# 에이전트별로, 그리고 전체로 시간과 토큰을 더합니다.
# setdefault는 에이전트마다 [시간, 토큰] 쌍을 [0, 0]에서 시작하게 만들어 줍니다.
by_agent = {}
for s in spans:
    totals = by_agent.setdefault(s["agent"], [0, 0])
    totals[0] += s["end"] - s["start"]
    totals[1] += s["tokens"]
print()
for agent, (time_units, tokens) in by_agent.items():
    print(f"  {agent:10} busy {time_units:2} time units, {tokens:5} tokens")
clock = spans[-1]["end"]
print(f"total: {clock} time units, {sum(s['tokens'] for s in spans)} tokens, "
      f"{sum(s['status'] == 'rejected' for s in spans)} rejected review(s)")

# %%
# 더 빠르게 할 수 있을까요? 조사 단계 셋은 서로 의존하지 않습니다. 동시에 실행한다면 셋을
# 더하는 대신 가장 긴 하나만 계산하면 됩니다.
research_times = [s["end"] - s["start"] for s in spans if s["agent"] == "researcher"]
parallel_clock = clock - sum(research_times) + max(research_times)
print(f"research steps one after another: {sum(research_times)} time units; in parallel: {max(research_times)}")
print(f"whole run: {clock} -> {parallel_clock} time units, with the same {sum(s['tokens'] for s in spans)} tokens")

# %%
# 모든 일이 한 단계씩 실행되었습니다. 추적을 보면 그 사실이 보이고, 반려된 초안이
# 한 라운드를 더 쓰게 한 곳("attention"의 두 번째 시도)도 보입니다. 병렬로 하면
# 시간은 아끼지만 토큰은 아끼지 못합니다.
# 해 보기: 작성자가 "search"의 첫 시도에서도 사실 하나를 빼먹게 해 보세요.
# 추적과 합계가 어떻게 바뀌나요?
