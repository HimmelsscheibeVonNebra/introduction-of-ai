# An orchestrator, three workers and a shared blackboard -- with a trace
# Multi-agent systems split a job between agents with different roles. Here
# an orchestrator breaks "make a study guide for three topics" into subtasks,
# delegates them to a researcher, a writer and a reviewer, and keeps every
# intermediate result on a shared BLACKBOARD. Each worker is a small scripted
# function standing in for an LLM-backed agent, so the run is reproducible.
# The orchestrator stays responsible: it checks every result before using it,
# and records a trace of who did what, when, and at what cost.

# %%
from collections import defaultdict

SOURCES = {
    "search": ["BFS expands the shallowest node first.", "UCS expands the cheapest node first.",
               "A* adds a heuristic h to the path cost g."],
    "probability": ["Bayes' rule reverses a conditional probability.", "Base rates matter."],
    "attention": ["Attention averages values weighted by query-key similarity.",
                  "A causal mask hides future tokens.", "Scores are divided by sqrt(d_k)."],
}


class Blackboard:
    """Shared state with a version per key, so a stale write is detected."""

    def __init__(self):
        self.data, self.version, self.history = {}, defaultdict(int), []

    def read(self, key):
        return self.data.get(key), self.version[key]

    def write(self, key, value, author, expected_version):
        if self.version[key] != expected_version:
            raise RuntimeError(f"conflict on {key!r}: {author} wrote from an old version")
        self.data[key] = value
        self.version[key] += 1
        self.history.append((key, author, self.version[key]))


class Tracer:
    """Records spans (agent, task, start, end, tokens) on a simulated clock."""

    def __init__(self):
        self.clock, self.spans = 0, []

    def span(self, agent, task, duration, tokens, status="ok"):
        self.spans.append({"agent": agent, "task": task, "start": self.clock,
                           "end": self.clock + duration, "tokens": tokens, "status": status})
        self.clock += duration


# %%
# Workers. Their "token" counts are made-up costs, standing in for LLM usage.
def researcher(topic, board, tracer):
    notes, v = board.read(f"notes/{topic}")
    facts = SOURCES[topic]
    board.write(f"notes/{topic}", facts, "researcher", v)
    tracer.span("researcher", f"research {topic}", duration=3, tokens=400 * len(facts))


def writer(topic, board, tracer, attempt):
    facts, _ = board.read(f"notes/{topic}")
    draft, v = board.read(f"draft/{topic}")
    text = " ".join(facts)
    if topic == "attention" and attempt == 1:
        text = text.replace(" A causal mask hides future tokens.", "")    # a careless first draft
    board.write(f"draft/{topic}", text, "writer", v)
    tracer.span("writer", f"write {topic} (try {attempt})", duration=4, tokens=600)


def reviewer(topic, board, tracer):
    facts, _ = board.read(f"notes/{topic}")
    draft, _ = board.read(f"draft/{topic}")
    missing = [f for f in facts if f not in draft]
    status = "ok" if not missing else "rejected"
    tracer.span("reviewer", f"review {topic}", duration=2, tokens=300, status=status)
    return missing


# %%
# The orchestrator: delegate, check, retry, assemble.
board, tracer = Blackboard(), Tracer()
for topic in SOURCES:
    researcher(topic, board, tracer)
    for attempt in (1, 2, 3):
        writer(topic, board, tracer, attempt)
        missing = reviewer(topic, board, tracer)
        if not missing:
            break
        print(f"reviewer rejected {topic!r}, attempt {attempt}: missing {missing}")
guide = "\n".join(f"## {t}\n{board.read(f'draft/{t}')[0]}" for t in SOURCES)
print("\nstudy guide:\n" + guide)

# %%
# Coordination: what if two agents edit the same entry concurrently?
_, v = board.read("draft/search")
board.write("draft/search", "edited by writer A", "writer A", v)
try:
    board.write("draft/search", "edited by writer B", "writer B", v)       # B read the same old version
except RuntimeError as err:
    print("\nblackboard:", err)

# %%
print("\ntrace (simulated time units):")
for s in tracer.spans:
    bar = " " * s["start"] + "#" * (s["end"] - s["start"])
    print(f"  {s['agent']:10} {s['task']:26} {s['status']:8} |{bar}")

by_agent = defaultdict(lambda: [0, 0])
for s in tracer.spans:
    by_agent[s["agent"]][0] += s["end"] - s["start"]
    by_agent[s["agent"]][1] += s["tokens"]
print()
for agent, (time_units, tokens) in by_agent.items():
    print(f"  {agent:10} busy {time_units:2} time units, {tokens:5} tokens")
print(f"total: {tracer.clock} time units, {sum(s['tokens'] for s in tracer.spans)} tokens, "
      f"{sum(s['status'] == 'rejected' for s in tracer.spans)} rejected review(s)")

# %%
# Everything ran one step at a time, so the three topics took
# 3 x (research + write + review) plus a rework. The research steps do not
# depend on each other: an orchestrator could run them in parallel and cut
# the wall-clock time -- at the same token cost. The trace is what lets you
# see that, and see where a rejected draft cost an extra round.
# Try: let the writer also skip a fact on "search" in its first attempt.
# How do the trace and the totals change?
