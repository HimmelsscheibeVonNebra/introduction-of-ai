# Crash, resume, and do not send the email twice
# A long agent run WILL be interrupted: a timeout, a lost connection, a restart. A journal (an
# append-only log of finished steps) lets the run resume where it stopped instead of starting over.
# But a step with an outside effect -- here, emailing a student -- may have happened just before the
# crash without being recorded. Re-running it naively sends a duplicate.
# An idempotency key makes the receiving side ignore the repeat.

# %%
# json writes and reads small records as text, tempfile makes a throw-away folder,
# Path handles file names.
import json
import tempfile
from pathlib import Path

# The job: for each student, grade the report (step "grade:name"), then email the grade ("email:name").
STUDENTS = ["kim", "lee", "park", "choi", "jung"]

# %%
# The outside world: a mail system. It is a dictionary that remembers every email it delivered.
# If it "honours keys", a request whose key it has already seen is ignored as a repeat.
def make_mailer(honour_keys):
    return {"delivered": [], "seen_keys": set(), "honour_keys": honour_keys}


def send_email(mailer, to, key=None):
    if mailer["honour_keys"] and key in mailer["seen_keys"]:
        return "duplicate ignored"
    mailer["seen_keys"].add(key)
    mailer["delivered"].append(to)
    return "sent"


# Try the mail system on its own: the same request twice, with and without a key it honours.
m = make_mailer(honour_keys=True)
print("first request :", send_email(m, "kim", key="email:kim"))
print("second request:", send_email(m, "kim", key="email:kim"))

# %%
# The job itself. The journal is a file with one line per finished step.
# On start, read the journal to learn which steps are already done and skip them.
# After each step, append a line to the journal and flush it, so the line survives a crash.
# For the demonstration we can crash right after sending one email,
# BEFORE its journal line is written.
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
# Run the job twice: once without idempotency keys, once with. Each time we crash right after
# emailing "park", look at the journal, then resume and count the emails each student received.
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
# Without a journal the resumed run would redo all ten steps. With it, the 5 finished steps are
# skipped and only the remaining work is done. The step that crashed between "act" and "record"
# -- park's email -- runs again on resume. Repeating a grading step would be harmless (it computes
# the same grade), but a repeated email reaches park twice unless the receiving side recognises
# the repeated key.
# Rule of thumb: record intent before acting, make outside actions idempotent, and design every
# step so that "run it again" is safe.
# Try: crash after emailing "choi" instead. How many steps are skipped now?
