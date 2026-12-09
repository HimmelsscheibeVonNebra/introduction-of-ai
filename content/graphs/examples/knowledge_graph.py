# A small knowledge graph: facts as (subject, relation, object) triples
# Knowledge graphs store facts as edges between entities. Questions become
# graph queries: follow one edge, or chain several ("multi-hop"). This is the
# structured knowledge of Chapter 9 in a form that scales to millions of
# facts (Wikidata holds hundreds of millions), and that graph-based RAG uses
# (Chapter 32).

# %%
from collections import defaultdict, deque

triples = [
    ("Alan Turing", "born_in", "London"),
    ("Alan Turing", "worked_at", "University of Manchester"),
    ("Alan Turing", "proposed", "Turing test"),
    ("John McCarthy", "coined", "artificial intelligence"),
    ("John McCarthy", "organised", "Dartmouth workshop"),
    ("Dartmouth workshop", "held_in", "1956"),
    ("Frank Rosenblatt", "invented", "perceptron"),
    ("Marvin Minsky", "co-authored", "Perceptrons (book)"),
    ("Perceptrons (book)", "criticised", "perceptron"),
    ("Marvin Minsky", "attended", "Dartmouth workshop"),
    ("Geoffrey Hinton", "popularised", "backpropagation"),
    ("backpropagation", "trains", "neural network"),
    ("perceptron", "is_a", "neural network"),
    ("transformer", "is_a", "neural network"),
    ("GPT", "is_a", "transformer"),
    ("London", "located_in", "United Kingdom"),
    ("University of Manchester", "located_in", "Manchester"),
    ("Manchester", "located_in", "United Kingdom"),
]

out_edges = defaultdict(list)
in_edges = defaultdict(list)
for s, r, o in triples:
    out_edges[s].append((r, o))
    in_edges[o].append((r, s))
entities = set(out_edges) | set(in_edges)
print(f"{len(triples)} facts about {len(entities)} entities")

# %%
# One-hop queries
def query(subject=None, relation=None, obj=None):
    return [(s, r, o) for s, r, o in triples
            if (subject is None or s == subject) and (relation is None or r == relation)
            and (obj is None or o == obj)]


print("\nWhat did Alan Turing do?")
for _, r, o in query(subject="Alan Turing"):
    print(f"  {r} -> {o}")
print("Who attended or organised the Dartmouth workshop?",
      [s for s, r, o in query(obj="Dartmouth workshop")])

# %%
# Transitive reasoning: is_a and located_in chain.
def chain(start, relation):
    result, frontier = [], [start]
    while frontier:
        node = frontier.pop()
        for r, o in out_edges[node]:
            if r == relation and o not in result:
                result.append(o)
                frontier.append(o)
    return result


print("\nGPT is a ...", chain("GPT", "is_a"))
print("University of Manchester is located in ...", chain("University of Manchester", "located_in"))

# %%
# How are two entities connected? Breadth-first search over edges in both
# directions (Chapter 6) finds the shortest explanation path.
def explain(a, b):
    parent = {a: None}
    q = deque([a])
    while q:
        node = q.popleft()
        if node == b:
            break
        for r, o in out_edges[node]:
            if o not in parent:
                parent[o] = (node, r, "->")
                q.append(o)
        for r, s in in_edges[node]:
            if s not in parent:
                parent[s] = (node, r, "<-")
                q.append(s)
    if b not in parent:
        return None
    steps, node = [], b
    while parent[node] is not None:
        prev, r, d = parent[node]
        steps.append(f"{prev} -{r}-> {node}" if d == "->" else f"{node} -{r}-> {prev}")
        node = prev
    return steps[::-1]


for a, b in [("Frank Rosenblatt", "Marvin Minsky"), ("GPT", "Geoffrey Hinton")]:
    print(f"\nHow is {a} connected to {b}?")
    for step in explain(a, b):
        print("  ", step)

# %%
# Every answer comes with its evidence path -- something a language model's
# free-text answer does not give you. The weakness: the graph only knows
# what was put into it, so missing edges mean missing answers. Try: ask how
# "Alan Turing" is connected to "GPT". What edge would you add?
