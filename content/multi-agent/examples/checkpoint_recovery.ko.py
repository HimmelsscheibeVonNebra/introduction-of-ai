# 멈췄다가 다시 시작하기, 그리고 메일을 두 번 보내지 않기
# 긴 에이전트 실행은 반드시 중간에 끊깁니다. 시간 초과, 연결 끊김, 재시작. 저널(끝난 단계만
# 계속 덧붙여 적는 기록)이 있으면 처음부터 다시 하지 않고 멈춘 곳에서 이어서 할 수 있습니다.
# 하지만 바깥세상에 효과를 내는 단계 -- 여기서는 학생에게 메일 보내기 -- 는 멈추기 직전에
# 이미 일어났는데 기록되지 않았을 수 있습니다. 아무 대책 없이 다시 실행하면 메일이 두 번 갑니다.
# 멱등성 키가 있으면 받는 쪽이 반복된 요청을 무시합니다.

# %%
# json은 작은 기록을 글로 쓰고 읽고, tempfile은 일회용 폴더를 만들고,
# Path는 파일 이름을 다룹니다.
import json
import tempfile
from pathlib import Path

# 할 일: 학생마다 보고서를 채점하고(단계 "grade:이름"), 채점 결과를 메일로 보냅니다(단계 "email:이름").
STUDENTS = ["kim", "lee", "park", "choi", "jung"]

# %%
# 바깥세상인 메일 시스템입니다. 배달한 메일을 모두 기억하는 딕셔너리입니다.
# "honour_keys"가 참이면, 이미 본 키가 달린 요청은 반복으로 보고 무시합니다.
def make_mailer(honour_keys):
    return {"delivered": [], "seen_keys": set(), "honour_keys": honour_keys}


def send_email(mailer, to, key=None):
    if mailer["honour_keys"] and key in mailer["seen_keys"]:
        return "duplicate ignored"
    mailer["seen_keys"].add(key)
    mailer["delivered"].append(to)
    return "sent"


# 메일 시스템만 따로 시험해 봅니다. 같은 요청을 두 번 보내는데, 이 시스템은 키를 존중합니다.
m = make_mailer(honour_keys=True)
print("first request :", send_email(m, "kim", key="email:kim"))
print("second request:", send_email(m, "kim", key="email:kim"))

# %%
# 할 일 자체입니다. 저널은 끝난 단계마다 한 줄씩 적는 파일입니다.
# 시작할 때 저널을 읽어 이미 끝난 단계를 알아내고 건너뜁니다.
# 단계가 끝날 때마다 저널에 한 줄을 덧붙이고 flush해서, 그 줄이 멈춤에도 살아남게 합니다.
# 시연을 위해 메일 하나를 보낸 직후, 그 단계의 저널 줄을 쓰기 전에
# 멈추게 할 수 있습니다.
def run(journal_path, mailer, crash_after_send_of=None, use_keys=False):
    done = set()
    if journal_path.exists():
        done = {json.loads(line)["step"] for line in journal_path.read_text().splitlines()}
    work = {"graded": 0, "emails_attempted": 0, "skipped": 0}
    with journal_path.open("a") as journal:
        for s in STUDENTS:
            for step in (f"grade:{s}", f"email:{s}"):
                if step in done:
                    work["skipped"] += 1
                    continue
                if step.startswith("grade"):
                    work["graded"] += 1
                else:
                    work["emails_attempted"] += 1
                    key = step if use_keys else None
                    send_email(mailer, s, key=key)
                    if s == crash_after_send_of:
                        raise RuntimeError(f"crashed right after emailing {s}")
                journal.write(json.dumps({"step": step}) + "\n")
                journal.flush()
    return work


# %%
# 할 일을 두 번 실행합니다. 멱등성 키 없이 한 번, 키를 쓰고 한 번. 매번 "park"에게 메일을 보낸 직후
# 멈추고, 저널을 살펴본 뒤 이어서 실행하고, 학생마다 메일을 몇 통 받았는지 셉니다.
for use_keys in (False, True):
    print(f"\n=== idempotency keys {'ON' if use_keys else 'OFF'} ===")
    journal = Path(tempfile.mkdtemp()) / "journal.jsonl"
    mailer = make_mailer(honour_keys=use_keys)
    try:
        run(journal, mailer, crash_after_send_of="park", use_keys=use_keys)
    except RuntimeError as err:
        print("first run:", err)
    finished = [json.loads(line)["step"] for line in journal.read_text().splitlines()]
    print("journal has", len(finished), "finished steps:", finished)
    work = run(journal, mailer, use_keys=use_keys)
    print("resumed run:", work)
    print("emails delivered:", mailer["delivered"])
    dupes = sorted({s for s in mailer["delivered"] if mailer["delivered"].count(s) > 1})
    print("duplicates:", dupes or "none")

# %%
# 저널이 없었다면 이어서 한 실행은 열 단계를 모두 다시 했을 것입니다.
# 저널이 있으면 끝난 5단계는 건너뛰고
# 남은 일만 합니다. "행동"과 "기록" 사이에서 멈춘 단계 -- park의 메일 --
# 은 이어서 할 때 다시 실행됩니다. 채점 단계를 되풀이하는 것은 해롭지 않지만(같은 점수가
# 나옵니다), 메일을 되풀이하면 받는 쪽이 반복된 키를 알아보지 못하는 한 park가 두 번 받습니다.
# 경험 법칙: 행동하기 전에 의도를 기록하고, 바깥에 대한 행동은 멱등하게 만들고,
# 모든 단계를 "다시 실행해도" 안전하게 설계하세요.
# 해 보기: 대신 "choi"에게 메일을 보낸 뒤에 멈추게 해 보세요. 이제 몇 단계를 건너뛰나요?
