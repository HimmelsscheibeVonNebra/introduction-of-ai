# An agent as an execution system: loop, tools, permissions, audit log
# An LLM agent repeats: think -> propose a tool call -> the RUNTIME checks and runs it -> the result
# comes back as an observation. The model only PROPOSES; the runtime decides what really happens.
# Here we build that runtime: tool schemas, argument checks, a permission policy, a sandbox folder
# and an audit log. The "model" is a SCRIPTED stand-in (a fixed list of proposals, not a real LLM),
# so every run is identical -- including one bad argument and three requests that must be refused.

# %%
# Python's built-in tools for JSON text, temporary folders and file paths.
import json
import tempfile
from pathlib import Path

# The sandbox: a fresh temporary folder that is the only place the agent may touch.
# We put two small note files in it for the agent to read.
SANDBOX = Path(tempfile.mkdtemp(prefix="agent_sandbox_")).resolve()
(SANDBOX / "notes_week1.txt").write_text("Search: BFS finds fewest steps; UCS finds cheapest path.\n")
(SANDBOX / "notes_week2.txt").write_text("A* uses g + h; admissible h keeps it optimal.\n")

# %%
# Tool schemas: for each tool, its description and its arguments (name -> type).
# The model is shown the description and arguments. The "effect" is kept for the RUNTIME only:
# is this tool safe to read with, or does it change something?
TOOLS = {
    "list_files": {"description": "List files in the workspace.", "args": {}, "effect": "read"},
    "read_file": {"description": "Read a text file.", "args": {"path": str}, "effect": "read"},
    "write_file": {"description": "Create or overwrite a text file.", "args": {"path": str, "text": str}, "effect": "write"},
    "delete_file": {"description": "Delete a file.", "args": {"path": str}, "effect": "destructive"},
    "send_email": {"description": "Send an email.", "args": {"to": str, "body": str}, "effect": "external"},
}

# Show the model's view of the tools, one line of JSON per tool (the format real tool-calling uses).
print("tools offered to the model:")
for name, tool in TOOLS.items():
    parameters = {arg: typ.__name__ for arg, typ in tool["args"].items()}
    print("  " + json.dumps({"name": name, "description": tool["description"], "parameters": parameters}))

# %%
# Check 1: is a path inside the sandbox? resolve() removes ".." parts, so "../../etc/passwd"
# is turned into its real location, which is outside our folder.
def inside_sandbox(path):
    target = (SANDBOX / path).resolve()
    return target == SANDBOX or SANDBOX in target.parents


# Check 2: are the arguments the ones the schema asks for? Returns an error message, or None if fine.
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


# Try the checks on their own before the agent uses them.
print("\nvalidate read_file(path='notes_week1.txt') ->", validate("read_file", {"path": "notes_week1.txt"}))
print("validate read_file(file='x.txt')           ->", validate("read_file", {"file": "x.txt"}))
print("validate read_file(path='../../etc/passwd') ->", validate("read_file", {"path": "../../etc/passwd"}))

# %%
# The permission policy: what to do with each effect class.
# read -> allow by itself; write and destructive -> ask the user; external -> deny in this deployment.
def policy(name):
    effect = TOOLS[name]["effect"]
    return {"read": "allow", "write": "ask", "destructive": "ask", "external": "deny"}[effect]


# A stand-in for asking the user. It is scripted: the user says yes to writes and no to everything else.
def human_approves(name, args):
    return name == "write_file"


# The only place where anything really happens: run the tool inside the sandbox.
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


print("\npolicy per tool:", {name: policy(name) for name in TOOLS})

# %%
# The scripted stand-in for the model: each step is (thought, tool, arguments).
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

# %%
# The agent loop. For every proposal the runtime first validates it, then applies the policy,
# and only then executes. Whatever happens becomes the "observation" the model would see next.
# Every proposal and decision is also appended to the audit log.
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
    print(f"   act:   {name}({args})")
    print(f"   [{decision}] observe: {str(observation).strip()[:80]}")

# %%
# Read the audit log back, and count how often each decision was made.
print("\naudit log:")
for row in audit:
    print(f"  step {row['step']}: {row['tool']:11} {row['decision']}")
counts = {d: sum(r["decision"] == d for r in audit) for d in ["auto", "approved", "invalid", "denied", "refused by user"]}
print("summary:", counts)

# %%
# The run is over, but its effect is not: summary.txt now exists, and would still exist if the
# program crashed right now. Nothing "undoes" a tool call by itself.
print("\nworkspace after the agent finished:", sorted(p.name for p in SANDBOX.iterdir()))
print("summary.txt contains:", (SANDBOX / "summary.txt").read_text().strip())

# %%
# Every refusal happened in the RUNTIME, not in the model: validation caught the wrong argument
# name, the sandbox check caught the path escape, the policy denied email outright and the user
# declined the deletion. The model never has to be trusted to obey; it only has to be unable to
# bypass the checks.
# Try: change policy() so that "write" is "allow", rerun, and decide whether that is acceptable
# for (a) a homework helper and (b) an agent with access to your real documents.
