"""Measure retrieval on labelled questions and save numbers and charts to results/.

    python benchmark.py <folder with the documents> [questions.json]

Choices (chunk size, mode, refusal threshold) are made on the "dev" questions only.
Every reported score comes from the "test" questions, which took no part in choosing.
"""
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rag import MODES, Retriever, load_pages, local_models, split

SIZES = (400, 800, 1200)
NAMES = {"faiss": "FAISS only", "bm25": "Keyword (BM25)", "hybrid": "Hybrid", "rerank": "Hybrid + reranker"}
OUT = Path(__file__).parent / "results"


def rank_of_gold(retriever, question, mode, k=4) -> int:
    """Position (1 to k) of the first chunk from a correct page, or 0."""
    gold = {tuple(g) for g in question["gold"]}
    for rank, doc in enumerate(retriever.search(question["question"], mode, k), 1):
        if (doc.metadata["file"], doc.metadata["page"]) in gold:
            return rank
    return 0


def metrics(ranks: list[int]) -> dict:
    return {"top1": sum(r == 1 for r in ranks) / len(ranks),
            "top4": sum(r > 0 for r in ranks) / len(ranks),
            "mrr": sum(1 / r for r in ranks if r) / len(ranks)}


def interval(ranks: list[int], key: str, rounds: int = 2000) -> list[float]:
    """95% bootstrap interval: how much the score could move with another set of questions."""
    rng = random.Random(0)
    values = sorted(metrics(rng.choices(ranks, k=len(ranks)))[key] for _ in range(rounds))
    return [values[int(rounds * 0.025)], values[int(rounds * 0.975)]]


def best_threshold(inside: list[float], outside: list[float]) -> float:
    """The cut that best keeps covered questions and rejects uncovered ones, weighted equally."""
    points = sorted(set(inside + outside))
    cuts = [(a + b) / 2 for a, b in zip(points, points[1:])]
    return max(cuts, key=lambda c: gate_scores(inside, outside, c)["balanced_accuracy"])


def gate_scores(inside, outside, cut) -> dict:
    kept = sum(s >= cut for s in inside) / len(inside)
    rejected = sum(s < cut for s in outside) / len(outside)
    return {"covered_kept": kept, "uncovered_rejected": rejected, "balanced_accuracy": (kept + rejected) / 2}


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "eval" / "questions.json"
    questions = json.loads(path.read_text(encoding="utf-8"))
    pick = lambda split_name, covered: [q for q in questions if q["split"] == split_name and bool(q["gold"]) == covered]
    dev, test = pick("dev", True), pick("test", True)

    pages = load_pages(sys.argv[1])
    embeddings, reranker = local_models()
    OUT.mkdir(exist_ok=True)

    retrievers, sizes = {}, {}
    for size in SIZES:
        chunks = split(pages, size, int(size * 0.15))
        started = time.perf_counter()
        retrievers[size] = Retriever(chunks, embeddings, reranker)
        seconds = time.perf_counter() - started
        sizes[size] = {"chunks": len(chunks), "index_seconds": round(seconds, 1),
                       "dev": {m: metrics([rank_of_gold(retrievers[size], q, m) for q in dev]) for m in MODES}}
        print(f"chunk size {size}: {len(chunks)} chunks, indexed in {seconds:.0f}s")

    size, mode = max(((s, m) for s in SIZES for m in MODES), key=lambda x: sizes[x[0]]["dev"][x[1]]["mrr"])
    print(f"chosen on dev: chunk size {size}, {NAMES[mode]}")
    retriever = retrievers[size]

    ranks, results = {}, {}
    for m in MODES:
        ranks[m], times = [], []
        for q in test:
            started = time.perf_counter()
            ranks[m].append(rank_of_gold(retriever, q, m))
            times.append((time.perf_counter() - started) * 1000)
        results[m] = {**metrics(ranks[m]), "median_ms": round(statistics.median(times), 1),
                      "top1_interval": interval(ranks[m], "top1"), "mrr_interval": interval(ranks[m], "mrr")}

    # Refusal gate: two candidate signals, each tuned on dev and scored on test.
    def rerank_score(q):
        return retriever.search(q["question"], "rerank", 1)[0].metadata["score"]

    def similarity(q):
        distance = retriever.vectors.similarity_search_with_score(q["question"], k=1)[0][1]
        return 1 - float(distance) / 2  # FAISS gives squared L2 distance between unit vectors

    gates, scores = {}, {}
    for name, signal in (("reranker score", rerank_score), ("embedding similarity", similarity)):
        values = {(s, c): [signal(q) for q in pick(s, c)] for s in ("dev", "test") for c in (True, False)}
        cut = best_threshold(values[("dev", True)], values[("dev", False)])
        gates[name] = {"threshold": cut, **gate_scores(values[("test", True)], values[("test", False)], cut)}
        scores[name] = (values[("test", True)], values[("test", False)], cut)

    summary = {
        "documents": len({p.metadata["file"] for p in pages}), "pages": len(pages),
        "questions": {"dev_covered": len(dev), "test_covered": len(test),
                      "dev_uncovered": len(pick("dev", False)), "test_uncovered": len(pick("test", False))},
        "chunk_sizes": sizes, "chosen": {"chunk_size": size, "mode": mode},
        "test": results, "gate": gates,
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(OUT / "per_question.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question", *[f"rank_{m} (0 = not in top 4)" for m in MODES]])
        writer.writerows([q["question"], *[ranks[m][i] for m in MODES]] for i, q in enumerate(test))
    charts(summary, scores)

    print(f"\ntest set ({len(test)} questions)\n{'setup':18} {'top-1':>6} {'top-4':>6} {'MRR':>6} {'ms':>7}")
    for m in MODES:
        r = results[m]
        print(f"{NAMES[m]:18} {r['top1']:6.2f} {r['top4']:6.2f} {r['mrr']:6.2f} {r['median_ms']:7.1f}")
    for name, g in gates.items():
        print(f"gate on {name}: cut {g['threshold']:.3f}, keeps {g['covered_kept']:.0%} of covered, "
              f"rejects {g['uncovered_rejected']:.0%} of uncovered")


def charts(summary, scores):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colours = ("#1f4e79", "#2e86c1", "#a9cce3")

    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=160)
    x = np.arange(len(MODES))
    for i, (key, label) in enumerate((("top1", "Right page first"), ("top4", "Right page in top 4"), ("mrr", "MRR"))):
        values = [summary["test"][m][key] for m in MODES]
        bars = ax.bar(x + (i - 1) * 0.27, values, 0.27, label=label, color=colours[i])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=1)
    ax.set_xticks(x, [NAMES[m] for m in MODES])
    ax.set_ylim(0, 1.15)
    ax.set_title(f"Retrieval on {summary['questions']['test_covered']} held-out questions, {summary['pages']} pages")
    ax.legend(frameon=False, ncols=3, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / "retrieval_modes.png")

    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=160)
    for m in MODES:
        ax.plot(SIZES, [summary["chunk_sizes"][s]["dev"][m]["mrr"] for s in SIZES], marker="o", label=NAMES[m])
    ax.set_xticks(SIZES)
    ax.set_xlabel("chunk size (characters)")
    ax.set_ylabel("MRR on dev questions")
    ax.set_title("Effect of chunk size")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chunk_size.png")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), dpi=160)
    for ax, (name, (inside, outside, cut)) in zip(axes, scores.items()):
        bins = np.linspace(min(inside + outside), max(inside + outside), 18)
        ax.hist(inside, bins=bins, alpha=0.75, label="covered", color=colours[0])
        ax.hist(outside, bins=bins, alpha=0.65, label="not covered", color="#e67e22")
        ax.axvline(cut, color="black", linestyle="--", linewidth=1)
        ax.set_title(name, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Telling covered from uncovered questions (dashed line = threshold from dev)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "refusal_gate.png")


if __name__ == "__main__":
    main()
