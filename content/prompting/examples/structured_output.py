# Structured output: validate, then repair
# Programs need data, not prose: "return JSON with these fields". Language
# models usually comply but sometimes don't -- extra text, a trailing comma,
# a number written as a word, a missing field. The robust pattern is:
# parse -> validate against a schema -> on failure, send the exact error
# back and ask for a corrected answer, with a limit on retries.
# NOTE: there is no real LLM here. `stand_in_model` is a scripted stand-in
# that makes the kinds of mistakes real models make, so the loop can be run
# and tested offline. Swap in a real API call to use it for real.

# %%
import json
import random

SCHEMA = {                     # field -> (type, extra check)
    "title": (str, lambda v: 0 < len(v) <= 80),
    "difficulty": (str, lambda v: v in {"easy", "medium", "hard"}),
    "minutes": (int, lambda v: 1 <= v <= 240),
    "topics": (list, lambda v: len(v) > 0 and all(isinstance(t, str) for t in v)),
}


def validate(text):
    """Return (data, None) if valid, else (None, error message)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None, "No JSON object found. Reply with only a JSON object."
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        return None, f"Invalid JSON: {e.msg} at position {e.pos}."
    for field, (typ, check) in SCHEMA.items():
        if field not in data:
            return None, f"Missing field '{field}'."
        if not isinstance(data[field], typ) or isinstance(data[field], bool):
            return None, f"Field '{field}' must be of type {typ.__name__}, got {type(data[field]).__name__}."
        if not check(data[field]):
            return None, f"Field '{field}' has an invalid value: {data[field]!r}."
    extra = set(data) - set(SCHEMA)
    if extra:
        return None, f"Unexpected fields: {sorted(extra)}."
    return data, None


# %%
GOOD = '{"title": "Gradient descent", "difficulty": "medium", "minutes": 45, "topics": ["loss", "learning rate"]}'
MISTAKES = [
    'Sure! Here is the JSON:\n' + GOOD,                                                    # fine once extracted
    '{"title": "Gradient descent", "difficulty": "medium", "minutes": 45, "topics": ["loss",],}',  # trailing commas
    '{"title": "Gradient descent", "difficulty": "medium", "minutes": "forty-five", "topics": ["loss"]}',
    '{"title": "Gradient descent", "difficulty": "Medium", "minutes": 45, "topics": ["loss"]}',
    '{"title": "Gradient descent", "minutes": 45, "topics": ["loss"]}',
    'Gradient descent is a medium-difficulty topic that takes about 45 minutes.',
]


def stand_in_model(prompt, rng):
    """SCRIPTED STAND-IN for an LLM: usually right, sometimes wrong in a
    realistic way, and more likely to be right after it has seen an error."""
    p_ok = 0.6 if "Your previous answer was invalid" not in prompt else 0.85
    return GOOD if rng.random() < p_ok else rng.choice(MISTAKES)


def ask(task, rng, max_attempts=3, verbose=False):
    prompt = task
    for attempt in range(1, max_attempts + 1):
        reply = stand_in_model(prompt, rng)
        data, error = validate(reply)
        if verbose:
            print(f"  attempt {attempt}: {reply[:70]!r}{'...' if len(reply) > 70 else ''}")
            print(f"    -> {'valid' if data else error}")
        if data:
            return data, attempt
        prompt = f"{task}\nYour previous answer was invalid: {error}\nReturn only the corrected JSON."
    return None, max_attempts


task = 'Describe the lesson "Gradient descent" as JSON with fields title, difficulty (easy|medium|hard), minutes (integer), topics (list of strings).'
rng = random.Random(5)
for request in range(1, 5):
    print(f"request {request}:")
    ask(task, rng, verbose=True)

# %%
# Over many requests: how often do we end up with valid data?
for max_attempts in [1, 2, 3]:
    rng = random.Random(0)
    results = [ask(task, rng, max_attempts) for _ in range(1000)]
    ok = sum(d is not None for d, _ in results)
    calls = sum(a for _, a in results)
    print(f"up to {max_attempts} attempt(s): {ok / 10:.1f}% valid, {calls / 1000:.2f} model calls per request on average")

# %%
# Validation turns "usually right" into "right or a clear failure". The
# error message matters: telling the model exactly what was wrong gives it
# what it needs to fix it. Many APIs can also constrain decoding so only
# tokens that keep the output valid JSON can be sampled (Chapter 30), which
# removes syntax errors -- but not wrong values, so validate anyway.
# Try: make the validator also check that "minutes" is a multiple of 5.
