# Structured output: validate, then repair
# Programs need data, not prose: "return JSON with these fields". Language models usually
# comply but sometimes do not: extra text, a trailing comma, a number written as a word, a
# missing field. The robust pattern is: parse, validate against a schema, and on failure
# send the exact error back and ask for a corrected answer, with a limit on retries.
# NOTE: there is no real LLM here. `stand_in_model` is a scripted stand-in that makes the
# kinds of mistakes real models make, so the loop can be run and tested offline.

# %%
import json
import random

# JSON is text for data: {"name": value, ...}. json.loads turns that text into a Python
# dictionary, or raises an error if the text is not valid JSON. By hand first:
print(json.loads('{"minutes": 45}'))
try:
    json.loads('{"minutes": 45,}')
except json.JSONDecodeError as e:
    print("trailing comma ->", e.msg)

# The schema says what a correct answer looks like. For each field: its type, and a small
# check function (written with "lambda v: ...", a one-line function that takes the value v
# and returns True or False).
SCHEMA = {
    "title": (str, lambda v: 0 < len(v) <= 80),
    "difficulty": (str, lambda v: v in {"easy", "medium", "hard"}),
    "minutes": (int, lambda v: 1 <= v <= 240),
    "topics": (list, lambda v: len(v) > 0 and all(isinstance(t, str) for t in v)),
}


# The validator. It returns (data, None) if the reply is fine, or (None, error message).
# Step 1: find the JSON between the first "{" and the last "}", ignoring chatter around it.
# Step 2: parse it. Step 3: check each field in the schema. Step 4: reject unknown fields.
def validate(text):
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
# A correct answer, and six kinds of wrong ones that real models produce.
GOOD = '{"title": "Gradient descent", "difficulty": "medium", "minutes": 45, "topics": ["loss", "learning rate"]}'
MISTAKES = [
    'Sure! Here is the JSON:\n' + GOOD,
    '{"title": "Gradient descent", "difficulty": "medium", "minutes": 45, "topics": ["loss",],}',
    '{"title": "Gradient descent", "difficulty": "medium", "minutes": "forty-five", "topics": ["loss"]}',
    '{"title": "Gradient descent", "difficulty": "Medium", "minutes": 45, "topics": ["loss"]}',
    '{"title": "Gradient descent", "minutes": 45, "topics": ["loss"]}',
    'Gradient descent is a medium-difficulty topic that takes about 45 minutes.',
]

# Run the validator on each wrong answer by hand and read the error messages. They are
# what we will send back to the model.
for reply in MISTAKES:
    data, error = validate(reply)
    print("valid" if data else error)


# The stand-in model: right 60% of the time, and 85% of the time once the prompt contains an
# error message (real models also improve when told what was wrong). Otherwise it picks one
# of the mistakes at random. "rng" is a seeded random-number generator, so runs repeat.
def stand_in_model(prompt, rng):
    p_ok = 0.6 if "Your previous answer was invalid" not in prompt else 0.85
    return GOOD if rng.random() < p_ok else rng.choice(MISTAKES)


# The repair loop: ask, validate, and if invalid add the error to the prompt and ask again,
# up to max_attempts times. It returns the data (or None) and the number of attempts used.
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


# Watch four requests in detail.
task = 'Describe the lesson "Gradient descent" as JSON with fields title, difficulty (easy|medium|hard), minutes (integer), topics (list of strings).'
rng = random.Random(5)
for request in range(1, 5):
    print(f"request {request}:")
    ask(task, rng, verbose=True)

# %%
# Over 1000 requests: how often do we end up with valid data, and how many model calls does
# that cost on average?
for max_attempts in [1, 2, 3]:
    rng = random.Random(0)
    results = [ask(task, rng, max_attempts) for _ in range(1000)]
    ok = sum(d is not None for d, _ in results)
    calls = sum(a for _, a in results)
    print(f"up to {max_attempts} attempt(s): {ok / 10:.1f}% valid, {calls / 1000:.2f} model calls per request on average")

# %%
# Validation turns "usually right" into "right or a clear failure". The error message
# matters: telling the model exactly what was wrong gives it what it needs to fix it.
# Many APIs can also constrain decoding so only tokens that keep the output valid JSON can
# be sampled (see the serving chapter), which removes syntax errors but not wrong values,
# so validate anyway.
# Try: make the validator also check that "minutes" is a multiple of 5.
