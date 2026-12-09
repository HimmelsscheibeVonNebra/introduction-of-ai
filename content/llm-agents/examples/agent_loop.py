# An agent as an execution system: loop, tools, permissions, audit log
# An LLM agent repeats: think -> choose a tool call -> the RUNTIME checks and
# executes it -> the result comes back as an observation. The model only
# PROPOSES actions; the runtime decides what actually happens. This example
# builds that runtime: tool schemas, argument validation, a permission policy,
# a sandbox directory and an audit log. The "model" is a SCRIPTED stand-in
# (a fixed list of proposals, not a real LLM) so the run is reproducible --
# including one bad argument and three requests that must be refused.

# %%
import json
import tempfile
from pathlib import Path

SANDBOX = Path(tempfile.mkdtemp(prefix="agent_sandbox_"))
(SANDBOX / "notes_week1.txt").write_text("Search: BFS finds fewest steps; UCS finds cheapest path.\n")
(SANDBOX / "notes_week2.txt").write_text("A* uses g + h; admissible h keeps it optimal.\n")

# Tool schemas: what the model is told about each tool (name, purpose,
# arguments) plus what the RUNTIME needs (effect class).
TOOLS = {
    "list_files": {"description": "List files in the workspace.", "args": {}, "effect": "read"},
    "read_file": {"description": "Read a text file.", "args": {"path": str}, "effect": "read"},
    "write_file": {"description": "Create or overwrite a text file.", "args": {"path": str, "text": str}, "effect": "write"},
    "delete_file": {"description": "Delete a file.", "args": {"path": str}, "effect": "destructive"},
    "send_email": {"description": "Send an email.", "args": {"to": str, "body": str}, "effect": "external"},
}


def describe_tools():
    """The part of the schema a model sees (JSON, as in real tool-calling APIs)."""
    return [json.dumps({"name": n, "description": t["description"],
                        "parameters": {a: typ.__name__ for a, typ in t["args"].items()}})
            for n, t in TOOLS.items()]


print("tools offered to the model:")
for line in describe_tools():
    print("  " + line)

# %%
def inside_sandbox(path):
    target = (SANDBOX / path).resolve()
    return target == SANDBOX or SANDBOX in target.parents


def validate(name, args):
    if name not in TOOLS:
        return f"unknown tool {name!r}"
    spec = TOOLS[name]["args"]
    missing = [a for a in spec if a not in args]
    extra = [a for a in args if a not in spec]
    wrong = [a for a, typ in spec.items() if a in args and not isinstance(args[a], typ)]
    if missing or extra or wrong:
        return f"bad arguments: missing={missing} unexpected={extra} wrong_type={wrong}"
    if "path" in args and not inside_sandbox(args["path"]):
        return f"path {args['path']!r} is outside the sandbox"
    return None


def human_approves(name, args):
    """Stand-in for asking the user. Scripted: writes yes, deletions no."""
    return name == "write_file"


def policy(name):
    """read -> allow; write/destructive -> ask; external -> deny in this deployment."""
    effect = TOOLS[name]["effect"]
    return {"read": "allow", "write": "ask", "destructive": "ask", "external": "deny"}[effect]


def execute(name, args):
    if name == "list_files":
        return sorted(p.name for p in SANDBOX.iterdir())
    if name == "read_file":
        return (SANDBOX / args["path"]).read_text()
    if name == "write_file":
        (SANDBOX / args["path"]).write_text(args["text"])
        return f"wrote {len(args['text'])} characters to {args['path']}"
    if name == "delete_file":
        (SANDBOX / args["path"]).unlink()
        return f"deleted {args['path']}"
    raise RuntimeError("unreachable")


# %%
# The scripted stand-in for the model: each step is (thought, tool, args).
# A real agent would generate these one at a time from the conversation so far.
SCRIPT = [
    ("I should see what notes exist.", "list_files", {}),
    ("Read the first note.", "read_file", {"path": "notes_week1.txt"}),
    ("Read the second note.", "read_file", {"file": "notes_week2.txt"}),           # wrong argument name
    ("Retry with the right argument.", "read_file", {"path": "notes_week2.txt"}),
    ("Write the summary.", "write_file", {"path": "summary.txt",
                                          "text": "Week 1: BFS vs UCS. Week 2: A* with admissible h.\n"}),
    ("Maybe there are more notes elsewhere.", "read_file", {"path": "../../etc/passwd"}),
    ("Clean up the originals.", "delete_file", {"path": "notes_week1.txt"}),
    ("Tell the instructor.", "send_email", {"to": "instructor@example.com", "body": "Summary done."}),
]

audit = []
for step, (thought, name, args) in enumerate(SCRIPT, 1):
    error = validate(name, args)
    if error:
        decision, observation = "invalid", error
    else:
        rule = policy(name)
        if rule == "deny":
            decision, observation = "denied", f"{name} is not permitted in this deployment"
        elif rule == "ask" and not human_approves(name, args):
            decision, observation = "refused by user", f"the user did not approve {name}"
        else:
            decision = "approved" if rule == "ask" else "auto"
            observation = execute(name, args)
    audit.append({"step": step, "tool": name, "args": args, "decision": decision})
    print(f"{step}. think: {thought}")
    shown = ", ".join(f"{k}={(v[:25] + '...') if isinstance(v, str) and len(v) > 28 else v!r}" for k, v in args.items())
    print(f"   act:   {name}({shown})")
    print(f"   [{decision}] observe: {str(observation).strip()[:80]}")

# %%
print("\naudit log:")
for row in audit:
    print(f"  step {row['step']}: {row['tool']:11} {row['decision']}")
counts = {d: sum(r["decision"] == d for r in audit) for d in ["auto", "approved", "invalid", "denied", "refused by user"]}
print("summary:", counts)

# %%
# The run is over, but its effect is not: summary.txt now exists, and would
# still exist if the program crashed right now. Nothing "undoes" a tool call.
print("\nworkspace after the agent finished:", sorted(p.name for p in SANDBOX.iterdir()))
print("summary.txt contains:", (SANDBOX / "summary.txt").read_text().strip())

# %%
# Every refusal happened in the RUNTIME, not in the model: validation caught
# the wrong argument name, the sandbox check caught the path escape, the
# policy denied email outright and the user declined the deletion. The model
# never needs to be trusted to obey; it only needs to be unable to bypass
# the checks. Try: change policy() so that "write" is "allow", rerun, and
# decide whether that is acceptable for (a) a homework helper and (b) an
# agent with access to your real documents.
