# An orchestrator, three workers and a shared blackboard -- with a trace
# Multi-agent systems split a job between agents with different roles. Here an orchestrator breaks
# "make a study guide for three topics" into subtasks, hands them to a researcher, a writer and a
# reviewer, and keeps every intermediate result on a shared BLACKBOARD. Each worker is a small
# scripted function standing in for an LLM-backed agent, so every run is identical.
# The orchestrator stays responsible: it checks every result before using it, and a trace records
# who did what, when, and at what cost.

# %%
# The "library" the researcher reads from: a few facts for each of three topics.
# A dictionary pairs each topic name with a list of sentences.
SOURCES = {
    "search": ["BFS expands the shallowest node first.", "UCS expands the cheapest node first.",
               "A* adds a heuristic h to the path cost g."],
    "probability": ["Bayes' rule reverses a conditional probability.", "Base rates matter."],
    "attention": ["Attention averages values weighted by query-key similarity.",
                  "A causal mask hides future tokens.", "Scores are divided by sqrt(d_k)."],
}

# %%
# The blackboard: a shared notice board where agents leave results.
# board_data holds the current value of each entry; board_version counts how many times
# each entry has been written. An agent that wants to write must say which version it read.
# If somebody wrote in the meantime, the versions differ and the write is refused as a conflict.
board_data = {}
board_version = {}


def board_read(key):
    return board_data.get(key), board_version.get(key, 0)


def board_write(key, value, author, expected_version):
    if board_version.get(key, 0) != expected_version:
        raise RuntimeError(f"conflict on {key!r}: {author} wrote from an old version")
    board_data[key] = value
    board_version[key] = expected_version + 1


# Try the blackboard on its own: two writers read version 0 of the same entry.
# The first write wins; the second would silently erase it, so it is refused instead.
_, v = board_read("demo")
board_write("demo", "edited by writer A", "writer A", v)
try:
    board_write("demo", "edited by writer B", "writer B", v)
except RuntimeError as err:
    print("blackboard:", err)

# %%
# The trace: a list of "spans". A span records which agent did which task, when it started and
# ended on a pretend clock, how many tokens it cost, and whether it worked. The next span starts
# when the previous one ends, because everything here runs one step at a time.
spans = []


def add_span(agent, task, duration, tokens, status="ok"):
    start = spans[-1]["end"] if spans else 0
    spans.append({"agent": agent, "task": task, "start": start,
                  "end": start + duration, "tokens": tokens, "status": status})


# %%
# The three workers. Their "token" counts are made-up costs standing in for LLM usage.
# The researcher copies the facts for a topic onto the board.
def researcher(topic):
    facts = SOURCES[topic]
    _, v = board_read(f"notes/{topic}")
    board_write(f"notes/{topic}", facts, "researcher", v)
    add_span("researcher", f"research {topic}", duration=3, tokens=400 * len(facts))


# The writer turns the facts into a draft. On the first try for "attention" it is careless
# and leaves out one sentence, so the reviewer has something to catch.
def writer(topic, attempt):
    facts, _ = board_read(f"notes/{topic}")
    _, v = board_read(f"draft/{topic}")
    text = " ".join(facts)
    if topic == "attention" and attempt == 1:
        text = text.replace(" A causal mask hides future tokens.", "")
    board_write(f"draft/{topic}", text, "writer", v)
    add_span("writer", f"write {topic} (try {attempt})", duration=4, tokens=600)


# The reviewer compares the draft with the facts and lists every fact that is missing.
def reviewer(topic):
    facts, _ = board_read(f"notes/{topic}")
    draft, _ = board_read(f"draft/{topic}")
    missing = [f for f in facts if f not in draft]
    status = "ok" if not missing else "rejected"
    add_span("reviewer", f"review {topic}", duration=2, tokens=300, status=status)
    return missing


# %%
# The orchestrator: for every topic, delegate research, then let the writer try up to three
# times, and accept a draft only after the reviewer finds nothing missing.
for topic in SOURCES:
    researcher(topic)
    for attempt in (1, 2, 3):
        writer(topic, attempt)
        missing = reviewer(topic)
        if not missing:
            break
        print(f"reviewer rejected {topic!r}, attempt {attempt}: missing {missing}")

# Assemble the study guide from the accepted drafts.
guide = "\n".join(f"## {t}\n{board_read(f'draft/{t}')[0]}" for t in SOURCES)
print("\nstudy guide:\n" + guide)

# %%
# Print the trace: one row per span, with a bar showing when it ran on the pretend clock.
print("\ntrace (simulated time units):")
for s in spans:
    bar = " " * s["start"] + "#" * (s["end"] - s["start"])
    print(f"  {s['agent']:10} {s['task']:26} {s['status']:8} |{bar}")

# %%
# Add up the time and tokens for each agent, then for the whole run.
# setdefault gives each agent a [time, tokens] pair that starts at [0, 0].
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
# What could be faster? The three research steps do not depend on each other. If they ran at the
# same time, only the longest of them would count instead of all three added together.
research_times = [s["end"] - s["start"] for s in spans if s["agent"] == "researcher"]
parallel_clock = clock - sum(research_times) + max(research_times)
print(f"research steps one after another: {sum(research_times)} time units; in parallel: {max(research_times)}")
print(f"whole run: {clock} -> {parallel_clock} time units, with the same {sum(s['tokens'] for s in spans)} tokens")

# %%
# Everything ran one step at a time. The trace is what lets you see that, and also see where a
# rejected draft cost an extra round (the second attempt at "attention"). Parallel work saves
# time but not tokens.
# Try: let the writer also skip a fact on "search" in its first attempt.
# How do the trace and the totals change?
