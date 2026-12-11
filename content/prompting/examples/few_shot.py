# Few-shot prompts: a model that copies the pattern
# A few-shot prompt shows the model a handful of "input -> output" examples before the real
# question. A real LLM then copies the pattern (this is called in-context learning), and it
# copies the examples' mistakes too. NOTE: there is no real LLM here. `copycat_model` is a
# scripted stand-in that labels a question like its most similar example, which is enough to
# show how examples change the answer, offline and repeatably.

# %%
# Task: label a student's question as "logistics" (dates, rooms, grades), "concept" (ideas)
# or "code" (programs). Each example is a pair: (question, label).
EXAMPLES = [
    ("when is the midterm exam", "logistics"),
    ("which room is the lecture in", "logistics"),
    ("can i submit the homework late", "logistics"),
    ("what does overfitting mean", "concept"),
    ("why does a larger model need more data", "concept"),
    ("what is the idea behind attention", "concept"),
    ("my python loop raises an index error", "code"),
    ("how do i print a numpy array shape", "code"),
    ("why does my function return none", "code"),
]


# Build the prompt text: an instruction, then each example as "Question: ... / Label: ...",
# then the new question with the label left empty for the model to fill in.
def build_prompt(examples, question):
    lines = ["Label each question as logistics, concept or code."]
    for q, label in examples:
        lines.append(f"Question: {q}\nLabel: {label}")
    lines.append(f"Question: {question}\nLabel:")
    return "\n\n".join(lines)


# Zero-shot (no examples) against three-shot (one example per label). A bigger prompt means
# more tokens to read and more cost, so examples are not free.
question = "what time does the lab open"
print(build_prompt([], question))
print("-" * 40)
print(build_prompt([EXAMPLES[0], EXAMPLES[3], EXAMPLES[6]], question))
print("words in the prompt: zero-shot", len(build_prompt([], question).split()),
      "| three-shot", len(build_prompt([EXAMPLES[0], EXAMPLES[3], EXAMPLES[6]], question).split()))

# %%
# The stand-in model. It ignores little words, then compares the question with every example
# by counting shared words, and copies the label of the example with the most shared words.
# With no examples it has nothing to copy and says "unknown". On a tie the LATER example
# wins, a little like real models favouring what they read last.
STOP = {"a", "the", "is", "do", "i", "my", "to", "in", "does", "what", "how", "why", "can", "of"}


def words(text):
    return {w for w in text.lower().split() if w not in STOP}


def copycat_model(examples, question):
    best_label, best_score = "unknown", 0
    for q, label in examples:
        score = len(words(q) & words(question))
        if score >= best_score and score > 0:
            best_label, best_score = label, score
    return best_label


# Twelve new questions with their true labels (the answer key we grade against).
TEST = [
    ("when is the final exam", "logistics"), ("which room is the lab session in", "logistics"),
    ("is the homework due friday", "logistics"), ("when are the office hours", "logistics"),
    ("what does a loss function mean", "concept"), ("why does attention need more memory", "concept"),
    ("what is the idea of regularization", "concept"), ("what does bias mean in a model", "concept"),
    ("my function raises an index error", "code"), ("how do i print the shape of a list", "code"),
    ("why does my loop return none", "code"), ("my numpy array has the wrong shape", "code"),
]


def accuracy(examples):
    right = sum(copycat_model(examples, q) == label for q, label in TEST)
    return right / len(TEST)


# Accuracy as we give the model 0, 3, 6 and 9 examples (taking them in a balanced order).
balanced = [EXAMPLES[i] for i in [0, 3, 6, 1, 4, 7, 2, 5, 8]]
for n in [0, 3, 6, 9]:
    print(f"{n} examples: accuracy {accuracy(balanced[:n]):.2f}")

# %%
# Examples can also mislead. Copy the 9 examples but flip the label of the example that
# matches many test questions, "which room is the lecture in", to "code". A copycat copies
# mistakes faithfully, so questions about rooms now get the wrong label.
spoiled = [(q, "code" if q == "which room is the lecture in" else label) for q, label in balanced]
print(f"9 examples, one wrong label: accuracy {accuracy(spoiled):.2f}")
print("question:", TEST[1][0])
print("  with the correct examples ->", copycat_model(balanced, TEST[1][0]))
print("  with the spoiled example  ->", copycat_model(spoiled, TEST[1][0]))

# Order matters too: the same 9 examples, reversed, can change tie-breaks.
print(f"same 9 examples, reversed order: accuracy {accuracy(balanced[::-1]):.2f}")

# %%
# More examples helped until they were enough; one wrong example cost accuracy; and the order
# of the examples changed the result. A real LLM is far more flexible than this copycat, but
# the lessons carry over: choose examples that are correct, varied and in the format you
# want back, and test the prompt on questions it has not seen.
# Try: reverse the examples before spoiling one, or add a fourth label "other" with two
# examples. How does the accuracy move?
