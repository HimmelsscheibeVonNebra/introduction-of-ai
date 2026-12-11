# 실행 시스템으로서의 에이전트: 루프, 도구, 권한, 감사 로그
# LLM 에이전트는 이것을 되풀이합니다. 생각 -> 도구 호출 제안 -> 런타임이 검사하고 실행 -> 결과가
# 관찰로 돌아옴. 모델은 제안만 하고, 실제로 무슨 일이 일어날지는 런타임이 정합니다.
# 여기서는 그 런타임을 만듭니다. 도구 스키마, 인자 검사, 권한 정책, 샌드박스 폴더, 감사 로그입니다.
# "모델"은 대본으로 짠 대역(고정된 제안 목록이며 진짜 LLM이 아닙니다)이어서 실행할 때마다
# 결과가 같습니다. 잘못된 인자 하나와 거부되어야 하는 요청 셋이 들어 있습니다.

# %%
# 파이썬에 기본으로 들어 있는 도구들입니다. JSON 글자, 임시 폴더, 파일 경로를 다룹니다.
import json
import tempfile
from pathlib import Path

# 샌드박스: 에이전트가 만져도 되는 유일한 장소인 새 임시 폴더입니다.
# 에이전트가 읽도록 그 안에 작은 메모 파일 두 개를 넣어 둡니다.
SANDBOX = Path(tempfile.mkdtemp(prefix="agent_sandbox_")).resolve()
(SANDBOX / "notes_week1.txt").write_text("Search: BFS finds fewest steps; UCS finds cheapest path.\n")
(SANDBOX / "notes_week2.txt").write_text("A* uses g + h; admissible h keeps it optimal.\n")

# %%
# 도구 스키마: 도구마다 설명과 인자(이름 -> 자료형)를 적어 둡니다.
# 모델에게는 설명과 인자만 보여 줍니다. "effect"(효과)는 런타임만 쓰려고 적어 둡니다.
# 읽기만 하는 안전한 도구인가, 무언가를 바꾸는 도구인가?
TOOLS = {
    "list_files": {"description": "List files in the workspace.", "args": {}, "effect": "read"},
    "read_file": {"description": "Read a text file.", "args": {"path": str}, "effect": "read"},
    "write_file": {"description": "Create or overwrite a text file.", "args": {"path": str, "text": str}, "effect": "write"},
    "delete_file": {"description": "Delete a file.", "args": {"path": str}, "effect": "destructive"},
    "send_email": {"description": "Send an email.", "args": {"to": str, "body": str}, "effect": "external"},
}

# 모델이 보는 도구 목록을 도구마다 JSON 한 줄로 보여 줍니다(실제 도구 호출 API가 쓰는 형식).
print("tools offered to the model:")
for name, tool in TOOLS.items():
    parameters = {arg: typ.__name__ for arg, typ in tool["args"].items()}
    print("  " + json.dumps({"name": name, "description": tool["description"], "parameters": parameters}))

# %%
# 검사 1: 경로가 샌드박스 안에 있는가? resolve()는 ".." 부분을 없애 주므로
# "../../etc/passwd"는 우리 폴더 밖의 진짜 위치로 바뀝니다.
def inside_sandbox(path):
    target = (SANDBOX / path).resolve()
    return target == SANDBOX or SANDBOX in target.parents


# 검사 2: 인자가 스키마가 요구하는 그대로인가? 오류 메시지를 돌려주고, 문제가 없으면 None입니다.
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


# 에이전트가 쓰기 전에 검사 함수를 따로 시험해 봅니다.
print("\nvalidate read_file(path='notes_week1.txt') ->", validate("read_file", {"path": "notes_week1.txt"}))
print("validate read_file(file='x.txt')           ->", validate("read_file", {"file": "x.txt"}))
print("validate read_file(path='../../etc/passwd') ->", validate("read_file", {"path": "../../etc/passwd"}))

# %%
# 권한 정책: 효과의 종류마다 어떻게 할지 정합니다.
# read -> 알아서 허용, write와 destructive -> 사용자에게 묻기, external -> 이 배포에서는 거부.
def policy(name):
    effect = TOOLS[name]["effect"]
    return {"read": "allow", "write": "ask", "destructive": "ask", "external": "deny"}[effect]


# 사용자에게 묻는 일의 대역입니다. 대본대로, 사용자는 쓰기에는 예, 나머지에는 아니오라고 답합니다.
def human_approves(name, args):
    return name == "write_file"


# 실제로 무언가가 일어나는 유일한 곳: 샌드박스 안에서 도구를 실행합니다.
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
# 모델의 대역인 대본: 각 단계는 (생각, 도구, 인자)입니다.
# 진짜 에이전트는 지금까지의 대화를 보고 이것들을 한 번에 하나씩 만들어 냅니다.
SCRIPT = [
    ("I should see what notes exist.", "list_files", {}),
    ("Read the first note.", "read_file", {"path": "notes_week1.txt"}),
    ("Read the second note.", "read_file", {"file": "notes_week2.txt"}),           # 틀린 인자 이름
    ("Retry with the right argument.", "read_file", {"path": "notes_week2.txt"}),
    ("Write the summary.", "write_file", {"path": "summary.txt",
                                          "text": "Week 1: BFS vs UCS. Week 2: A* with admissible h.\n"}),
    ("Maybe there are more notes elsewhere.", "read_file", {"path": "../../etc/passwd"}),
    ("Clean up the originals.", "delete_file", {"path": "notes_week1.txt"}),
    ("Tell the instructor.", "send_email", {"to": "instructor@example.com", "body": "Summary done."}),
]

# %%
# 에이전트 루프. 제안마다 런타임이 먼저 검증하고, 정책을 적용하고, 그다음에야 실행합니다.
# 무슨 일이 일어나든 그 결과가 모델이 다음에 보게 될 "관찰"이 됩니다.
# 제안과 결정은 모두 감사 로그에도 추가합니다.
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
# 감사 로그를 다시 읽고, 결정이 각각 몇 번 내려졌는지 셉니다.
print("\naudit log:")
for row in audit:
    print(f"  step {row['step']}: {row['tool']:11} {row['decision']}")
counts = {d: sum(r["decision"] == d for r in audit) for d in ["auto", "approved", "invalid", "denied", "refused by user"]}
print("summary:", counts)

# %%
# 실행은 끝났지만 그 효과는 끝나지 않았습니다. summary.txt가 이제 존재하고, 지금 프로그램이
# 멈춰도 그대로 남아 있을 것입니다. 도구 호출은 저절로 되돌려지지 않습니다.
print("\nworkspace after the agent finished:", sorted(p.name for p in SANDBOX.iterdir()))
print("summary.txt contains:", (SANDBOX / "summary.txt").read_text().strip())

# %%
# 모든 거부는 모델이 아니라 런타임에서 일어났습니다. 검증이 틀린 인자 이름을 잡았고,
# 샌드박스 검사가 경로 탈출을 잡았고, 정책이 메일을 아예 거부했고, 사용자가 삭제를 거절했습니다.
# 모델이 말을 잘 듣는다고 믿을 필요는 없습니다.
# 검사를 우회하지 못하기만 하면 됩니다.
# 해 보기: policy()를 고쳐서 "write"를 "allow"로 바꾸고 다시 실행해 본 다음,
# 그것이 (가) 숙제 도우미와 (나) 내 실제 문서에 접근하는 에이전트에게 받아들일 만한지 판단해 보세요.
