# A tiny ELIZA
# Joseph Weizenbaum's ELIZA (1966) imitated a psychotherapist with nothing
# more than a few text rules, yet people felt understood. Read the rules,
# run the conversation, then decide for yourself: is this program intelligent?

# %%
# Rule type 1: if a sentence STARTS WITH these words, reuse the rest of it.
# Each rule is a pair: (the start to look for, a list of possible replies).
# In a reply, {} marks the spot where the rest of the sentence is pasted in.
START_RULES = [
    ("i need ", ["Why do you need {}?", "Would it really help you to get {}?"]),
    ("i am ", ["How long have you been {}?", "Why do you think you are {}?"]),
    ("i feel ", ["Tell me more about feeling {}.", "Do you often feel {}?"]),
]

# Rule type 2: if a sentence CONTAINS this word anywhere, give a fixed reply.
WORD_RULES = [
    ("mother", "Tell me more about your family."),
    ("because", "Is that the real reason?"),
]

# Replies for everything else. ELIZA takes turns between them.
DEFAULT_REPLIES = ["Please go on.", "I see. And what does that tell you?"]

# A dictionary that swaps "I" and "you", so "my exam" comes back as "your exam".
SWAP = {"i": "you", "me": "you", "my": "your", "am": "are",
        "you": "I", "your": "my", "myself": "yourself"}


# %%
# Swap the pronouns in a piece of text, one word at a time.
def swap_pronouns(text):
    new_words = []
    for word in text.split():
        new_words.append(SWAP.get(word, word))
    return " ".join(new_words)


# Choose a reply. `turn` counts the lines so far (0, 1, 2, ...), so that
# ELIZA can take turns between the replies of a rule.
def respond(sentence, turn):
    # Work in lower case, and drop a final full stop or exclamation mark.
    sentence = sentence.lower().strip(".! ")
    # Try the rules from top to bottom. The first rule that fits wins.
    for start, replies in START_RULES:
        if sentence.startswith(start):
            rest = sentence[len(start):]
            reply = replies[turn % len(replies)]
            return reply.format(swap_pronouns(rest))
    for word, reply in WORD_RULES:
        if word in sentence.split():
            return reply
    if sentence.endswith("?"):
        return "Why do you ask that?"
    return DEFAULT_REPLIES[turn % len(DEFAULT_REPLIES)]


# %%
# A conversation. ELIZA answers each line in turn.
conversation = [
    "I am worried about my AI exam.",
    "I need more time to study.",
    "Because my mother wants me to get an A.",
    "I feel nobody understands me.",
    "Do you understand me?",
    "The weather is nice today.",
]
for turn, line in enumerate(conversation):
    print("You:  ", line)
    print("ELIZA:", respond(line, turn))
    print()

# %%
# The same rules, fooled. ELIZA has no idea what any word means.
tricky = [
    "I am a computer program.",
    "I need you to stop asking questions.",
    "What is 2 + 2?",
]
for turn, line in enumerate(tricky):
    print("You:  ", line)
    print("ELIZA:", respond(line, turn))
    print()

# %%
# Try: add a START_RULES rule for sentences that begin with "i can't ", and a
# WORD_RULES rule for the word "computer". Then write three sentences of your
# own that make ELIZA look foolish.
