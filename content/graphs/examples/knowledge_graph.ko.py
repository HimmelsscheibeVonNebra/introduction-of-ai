# 작은 지식 그래프: (주어, 관계, 목적어) 삼중항으로 된 사실들
# 지식 그래프는 사실을 사물("엔티티") 사이의 간선으로 저장합니다. 질문은 그래프 질의가
# 됩니다. 간선 하나를 따라가거나 여러 개를 이어 갑니다("멀티홉"). 수백만 개의
# 사실로 늘릴 수 있는 구조화된 지식이며(Wikidata에는 수억 개가 있습니다), 언어
# 모델을 위한 그래프 기반 검색이 이것을 씁니다.

# %%
from collections import defaultdict, deque

# 사실 하나가 삼중항 (주어, 관계, 목적어)이며, 문자열 세 개의 튜플로 둡니다.
# 지식 그래프 전체는 이런 삼중항의 리스트입니다.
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

# 빠르게 찾기 위한 색인 두 개. defaultdict는 새 키마다 빈 리스트로 시작하는
# 딕셔너리입니다. out_edges["Alan Turing"]은 튜링에서 출발하는 사실들을,
# in_edges["London"]은 런던에서 끝나는 사실들을 담습니다.
out_edges = defaultdict(list)
in_edges = defaultdict(list)
for s, r, o in triples:
    out_edges[s].append((r, o))
    in_edges[o].append((r, s))
# 집합(set)은 이름을 한 번씩만 담고, "|"는 두 집합을 합칩니다. 이것이 모든 엔티티입니다.
entities = set(out_edges) | set(in_edges)
print(f"{len(triples)} facts about {len(entities)} entities")

# %%
# 한 단계 질의: 우리가 준 부분이 모두 맞는 삼중항만 남깁니다. None으로 둔 부분은
# 무엇이든 맞으므로, query(subject="Alan Turing")은 "튜링에 관한 모든 사실"입니다.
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
# 전이적 추론: GPT is_a transformer이고 transformer is_a neural network이면
# GPT is_a neural network입니다. chain()은 새로 따라갈 것이 없을 때까지 한 관계를
# 노드에서 노드로 계속 따라갑니다.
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
# 두 엔티티는 어떻게 연결되어 있을까요? 양방향 간선에 대한 너비 우선 탐색(탐색 장)이
# 가장 짧은 설명 경로를 찾습니다. 이웃을 먼저 모두 방문하고, 그다음 이웃의 이웃을
# 방문하면서 각 노드가 어디서 왔는지 기억합니다.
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
# 모든 답에는 근거 경로가 따라오는데, 언어 모델의 자유로운 글 답변은 이것을 주지
# 않습니다. 약점은, 그래프가 넣어 준 것만 안다는 것입니다. 간선이 없으면 답도 없습니다.

# %%
# 해 보기: "Alan Turing"이 "GPT"와 어떻게 연결되는지 물어보세요. 어떤 간선을 추가하면 될까요?
