# What the model actually sees: chat templates and the context budget
# A chat is a list of messages with roles. The model, however, reads ONE
# long token sequence. A chat template turns the messages into that sequence
# with special marker tokens; the model was fine-tuned on exactly that format.
# The format below follows a style used by several open models (ChatML-like);
# every model family defines its own, and using the wrong one degrades answers.

# %%
import re

messages = [
    {"role": "system", "content": "You are a teaching assistant for an AI course. Answer in two sentences."},
    {"role": "user", "content": "What is a KV cache?"},
    {"role": "assistant", "content": "It stores the attention keys and values of earlier tokens. "
                                     "New tokens then reuse them instead of recomputing the whole sequence."},
    {"role": "user", "content": "Why does it use so much memory?"},
]


def apply_template(messages, add_generation_prompt=True):
    text = ""
    for m in messages:
        text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    if add_generation_prompt:
        text += "<|im_start|>assistant\n"           # the model continues from here
    return text


prompt = apply_template(messages)
print(prompt)

# %%
# A rough tokenizer for counting (real ones are BPE, Chapter 23): special
# markers are single tokens, words and punctuation are tokens.
SPECIAL = ["<|im_start|>", "<|im_end|>"]


def tokens(text):
    return re.findall(r"<\|im_start\|>|<\|im_end\|>|\w+|[^\w\s]|\n", text)


toks = tokens(prompt)
print(f"{len(toks)} tokens; special tokens: {sum(t in SPECIAL for t in toks)}; "
      f"the system message alone: {len(tokens(apply_template(messages[:1], False)))}")

# %%
# The context window is finite. When a conversation grows past the budget,
# something has to go. A common policy: always keep the system message and
# the newest turns; drop (or summarise) the oldest.
long_chat = [messages[0]]
for i in range(1, 31):
    long_chat.append({"role": "user", "content": f"Question {i}: explain topic number {i} of the course in detail please."})
    long_chat.append({"role": "assistant", "content": f"Answer {i}: here is a two-sentence explanation of topic {i}. It covers the key idea."})
long_chat.append({"role": "user", "content": "Which topic did I ask about first?"})


def fit_to_budget(msgs, budget, reserve_for_answer=50):
    system, rest = msgs[0], msgs[1:]
    kept = []
    for m in reversed(rest):                       # newest first
        trial = [system] + [m] + kept
        if len(tokens(apply_template(trial))) + reserve_for_answer > budget:
            break
        kept.insert(0, m)
    return [system] + kept


for budget in [4000, 1000, 400]:
    fitted = fit_to_budget(long_chat, budget)
    first_user = next(m["content"][:12] for m in fitted if m["role"] == "user")
    print(f"budget {budget:4}: keeps {len(fitted) - 1:2} of {len(long_chat) - 1} messages, "
          f"{len(tokens(apply_template(fitted))):4} tokens; earliest question still visible: {first_user!r}")

# %%
# With a 400-token budget the model can no longer see "Question 1", so it
# cannot truthfully answer "which topic did I ask about first?" -- it may
# still answer confidently. Memory in chat products is built on top of this:
# summarise dropped turns into a short note, or store facts and retrieve them
# when relevant (Chapter 32).
# Try: change fit_to_budget to keep the FIRST user message as well. What does
# that cost, and when is it worth it?
