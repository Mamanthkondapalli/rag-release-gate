"""Offline release gate for retrieval and citation regressions."""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

DEFAULT_FIXTURE = Path(__file__).with_name("fixtures") / "support.json"


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def fixture_run(data, k, variant):
    """Generate a deterministic lexical demo run; timing itself can vary."""
    rows = {}
    for query in data["queries"]:
        start = time.perf_counter_ns()
        words = terms(query["question"])
        scores = [(len(words & terms(doc["text"])), doc["id"]) for doc in data["docs"]]
        ranked = [doc for score, doc in sorted(scores, key=lambda p: (-p[0], p[1])) if score]
        if variant == "regressed":
            ranked = sorted(ranked)
        ranked = ranked[:k]
        rows[query["id"]] = {
            "ranked": ranked,
            "citations": ranked[:1],
            "latency_ms": (time.perf_counter_ns() - start) / 1e6,
        }
    return rows


def score(data, rows, k):
    ids = {d["id"] for d in data["docs"]}
    labels = {q["id"]: set(q["relevant"]) for q in data["queries"]}
    if len(ids) != len(data["docs"]) or len(labels) != len(data["queries"]):
        raise ValueError("Fixture document and query IDs must be unique")
    if set(rows) != set(labels):
        raise ValueError("Run query IDs must match the fixture exactly")
    if not any(labels.values()) or all(labels.values()):
        raise ValueError("Fixture must include answerable and unanswerable queries")
    if any(not gold <= ids for gold in labels.values()):
        raise ValueError("Fixture relevance labels must reference known documents")

    per_query = {}
    times = []
    for qid, gold in labels.items():
        row = rows[qid]
        ranked, citations = row["ranked"], row["citations"]
        for values in (ranked, citations):
            if not isinstance(values, list) or any(not isinstance(d, str) for d in values):
                raise ValueError(f"{qid}: rankings and citations must be lists of IDs")
            if len(values) != len(set(values)):
                raise ValueError(f"{qid}: duplicate document IDs")
        if not set(ranked) <= ids:
            raise ValueError(f"{qid}: ranking contains an unknown document ID")
        latency = row.get("latency_ms")
        if latency is not None:
            if isinstance(latency, bool) or not isinstance(latency, (int, float)) or latency < 0 or not math.isfinite(latency):
                raise ValueError(f"{qid}: invalid latency")
            times.append(latency)
        top = ranked[:k]
        valid = set(citations) & set(top) & gold
        per_query[qid] = {
            "recall": len(gold & set(top)) / len(gold) if gold else None,
            "rr": next((1 / rank for rank, doc in enumerate(top, 1) if doc in gold), 0) if gold else None,
            "citation_checks": [len(valid), len(citations)],
            "citation_hit": bool(valid) if gold else None,
            "abstained": not citations if not gold else None,
        }

    def mean(key):
        xs = [q[key] for q in per_query.values() if q[key] is not None]
        return sum(xs) / len(xs)

    passed = sum(v["citation_checks"][0] for v in per_query.values())
    total = sum(v["citation_checks"][1] for v in per_query.values())
    metrics = {
        "recall_at_k": mean("recall"),
        "mrr_at_k": mean("rr"),
        "citation_precision": passed / total if total else 0.0,
        "citation_coverage": mean("citation_hit"),
        "abstention_rate": mean("abstained"),
    }
    return {
        "metrics": metrics,
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1] if len(times) == len(rows) else None,
        "queries": per_query,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--baseline", type=Path, help="Baseline run JSON; defaults to the lexical demo")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--candidate", type=Path, help="Candidate run JSON")
    group.add_argument("--demo-regression", action="store_true")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--max-drop", type=float, default=0.05, help="Maximum allowed drop in metric points")
    parser.add_argument("--json", type=Path, help="Also save the full report as JSON")
    args = parser.parse_args(argv)
    if args.k < 1 or not 0 <= args.max_drop <= 1:
        parser.error("k must be positive and max-drop must be between 0 and 1")

    try:
        read = lambda path: json.loads(path.read_text(encoding="utf-8"))
        data = read(args.fixture)
        baseline = score(data, read(args.baseline) if args.baseline else fixture_run(data, args.k, "baseline"), args.k)
        variant = "regressed" if args.demo_regression else "baseline"
        candidate = score(data, read(args.candidate) if args.candidate else fixture_run(data, args.k, variant), args.k)
        deltas = {key: candidate["metrics"][key] - value for key, value in baseline["metrics"].items()}
        failures = [key for key, delta in deltas.items() if delta < -args.max_drop - 1e-12]
        report = {"passed": not failures, "k": args.k, "max_drop": args.max_drop, "baseline": baseline,
                  "candidate": candidate, "deltas": deltas, "failures": failures}
        if args.json:
            args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"Invalid input: {error}", file=sys.stderr)
        return 2

    print(f"# RAG Release Gate: {'FAIL' if failures else 'PASS'}\n")
    print("| Metric | Baseline | Candidate | Change |\n| --- | ---: | ---: | ---: |")
    for key, delta in deltas.items():
        a, b = baseline["metrics"][key], candidate["metrics"][key]
        print(f"| {key} | {a:.3f} | {b:.3f} | {delta:+.3f} |")
    if baseline["p95_ms"] is not None and candidate["p95_ms"] is not None:
        print(f"\nObserved retrieval p95 (report only): {baseline['p95_ms']:.3f} ms -> {candidate['p95_ms']:.3f} ms")
    if failures:
        print("\nRegressions: " + ", ".join(failures))
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
