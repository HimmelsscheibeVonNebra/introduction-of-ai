# Story figure: Fisher's iris data (1936; flowers measured by Edgar Anderson).
# Real data from scikit-learn's bundled load_iris (150 flowers, 3 species).
# The split lines come from a depth-2 decision tree fitted here (petal length and petal width only).
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from sklearn.datasets import load_iris  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402


def draw(fig, ax, t):
    iris = load_iris()
    X = iris.data[:, 2:4]            # petal length, petal width (cm)
    y = iris.target
    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    acc = tree.score(X, y)
    tr = tree.tree_
    # thresholds: root, then the node on its "right" side
    root_f, root_t = tr.feature[0], tr.threshold[0]
    right = tr.children_right[0]
    r_f, r_t = tr.feature[right], tr.threshold[right]

    names = [t("세토사 (setosa)", "setosa"), t("버시컬러 (versicolor)", "versicolor"), t("버지니카 (virginica)", "virginica")]
    cols = [sf.BLUE, sf.AMBER, sf.RED]
    marks = ["o", "s", "^"]
    for k in range(3):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=34, color=cols[k], marker=marks[k], edgecolor=sf.INK, lw=0.5,
                   alpha=0.85, label=names[k])

    xmax, ymax = 7.2, 2.7
    ax.set_xlim(0.5, xmax)
    ax.set_ylim(-0.1, ymax)
    assert root_f == 0 or root_f == 1
    # draw the root split, then the second split on the side with larger values
    if root_f == 1:
        ax.axhline(root_t, color=sf.INDIGO, lw=2.2, ls="--")
        ax.text(0.6, root_t + 0.06, t(f"질문 1: 꽃잎 너비 ≤ {root_t:.2f} cm ?", f"question 1: petal width ≤ {root_t:.2f} cm ?"),
                color=sf.INDIGO, fontsize=9.5, fontweight="bold")
    else:
        ax.axvline(root_t, color=sf.INDIGO, lw=2.2, ls="--")
    if r_f == 1:
        ax.plot([0.5, xmax], [r_t, r_t], color=sf.GREEN, lw=2.2, ls="--")
        ax.text(0.6, r_t + 0.06, t(f"질문 2: 꽃잎 너비 ≤ {r_t:.2f} cm ?", f"question 2: petal width ≤ {r_t:.2f} cm ?"),
                color=sf.GREEN, fontsize=9.5, fontweight="bold")
    else:
        ax.plot([r_t, r_t], [root_t if root_f == 1 else -0.1, ymax], color=sf.GREEN, lw=2.2, ls="--")
    ax.set_xlabel(t("꽃잎 길이 (cm)", "petal length (cm)"), fontsize=10)
    ax.set_ylabel(t("꽃잎 너비 (cm)", "petal width (cm)"), fontsize=10)
    ax.set_title(t(f"피셔의 붓꽃 150송이와 깊이 2짜리 결정 트리 (훈련 정확도 {acc:.1%})",
                   f"Fisher's 150 iris flowers and a depth-2 decision tree (training accuracy {acc:.1%})"), fontsize=11)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)
    ax.spines[["top", "right"]].set_visible(False)
    print("splits:", root_f, root_t, r_f, r_t, "acc", acc)


sf.make(__file__, draw, size=(8.5, 4.8))
