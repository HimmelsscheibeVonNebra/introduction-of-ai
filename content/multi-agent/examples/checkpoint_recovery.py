# Crash, resume, and do not send the email twice
# A long agent run WILL be interrupted: a timeout, a lost connection, a
# restart. A journal (append-only log of finished steps) lets the run resume
# where it stopped instead of starting over. But a step with an external
# effect -- here, notifying a student -- may have happened just before the
# crash, without being recorded. Re-running it naively sends a duplicate.
# An idempotency key makes the external system ignore the repeat.

# %%
import json
import tempfile
from pathlib import Path

STUDENTS = ["kim", "lee", "park", "choi", "jung"]


class Mailer:
    """The outside world. Remembers what it delivered; optionally honours
    idempotency keys (a request with a key it has already seen is ignored)."""

    def __init__(self, honour_keys):
        self.delivered, self.seen_keys, self.honour_keys = [], set(), honour_keys

    def send(self, to, body, key=None):
        if self.honour_keys and key in self.seen_keys:
            return "duplicate ignored"
        self.seen_keys.add(key)
        self.delivered.append(to)
        return "sent"


class Crash(Exception):
    pass


def run(journal_path, mailer, crash_after_send_of=None, use_keys=False):
    """Grade each student's report, then email the grade. Steps already in the
    journal are skipped. Optionally crash right after sending one email --
    BEFORE the journal entry for that step is written."""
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
                    work["graded"] += 1                   # pretend this is expensive LLM work
                else:
                    work["emails_attempted"] += 1
                    key = step if use_keys else None      # the step name is a stable idempotency key
                    mailer.send(s, f"Your grade is ready, {s}.", key=key)
                    if s == crash_after_send_of:
                        raise Crash(f"crashed right after emailing {s}")
                journal.write(json.dumps({"step": step}) + "\n")
                journal.flush()                           # the entry survives a crash
    return work


# %%
for use_keys in (False, True):
    print(f"\n=== idempotency keys {'ON' if use_keys else 'OFF'} ===")
    journal = Path(tempfile.mkdtemp()) / "journal.jsonl"
    mailer = Mailer(honour_keys=use_keys)
    try:
        run(journal, mailer, crash_after_send_of="park", use_keys=use_keys)
    except Crash as err:
        print("first run:", err)
    print("journal has", len(journal.read_text().splitlines()), "finished steps")
    work = run(journal, mailer, use_keys=use_keys)                # resume
    print("resumed run:", work)
    print("emails delivered:", mailer.delivered)
    dupes = sorted({s for s in mailer.delivered if mailer.delivered.count(s) > 1})
    print("duplicates:", dupes or "none")

# %%
# Without a journal the resumed run would re-grade all five reports. With it,
# the 5 finished steps are skipped and only the remaining work is done. The
# step that crashed between "act" and "record" -- park's email -- runs again
# on resume. Repeating a grading step would be harmless (it computes the same
# grade), but a repeated email reaches park twice unless the receiving side
# recognises the repeated key.
# Rule of thumb: record intent before acting, make external actions
# idempotent, and design every step so that "run it again" is safe.
# Try: crash after emailing "choi" instead. How many steps are skipped now?
