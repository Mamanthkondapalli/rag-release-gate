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


def access_policy(data):
    """Return per-query document allowlists; opt-in must cover every query."""
    queries = data["queries"]
    if not any("allowed_docs" in q for q in queries):
        return None
    ids = {doc["id"] for doc in data["docs"]}
    policy = {}
    for q in queries:
        qid = q["id"]
        allowed = q.get("allowed_docs")
        if not isinstance(allowed, list) or any(not isinstance(d, str) for d in allowed):
            raise ValueError(f"{qid}: allowed_docs must be a list of IDs on every query")
        scope = set(allowed)
        if len(scope) != len(allowed):
            raise ValueError(f"{qid}: allowed_docs contains duplicate IDs")
        if not scope <= ids:
            raise ValueError(f"{qid}: allowed_docs references unknown document IDs")
        if not set(q["relevant"]) <= scope:
            raise ValueError(f"{qid}: relevance labels must be within allowed_docs")
        policy[qid] = scope
    return policy


def fixture_run(data, k, variant):
    """Generate a deterministic lexical demo run; timing itself can vary."""
    rows = {}
    policy = access_policy(data)
    for query in data["queries"]:
        start = time.perf_counter_ns()
        words = terms(query["question"])
        scores = [(len(words & terms(doc["text"])), doc["id"]) for doc in data["docs"]]
        ranked = [
            doc for score, doc in sorted(scores, key=lambda p: (-p[0], p[1]))
            if score and (policy is None or doc in policy[query["id"]])
        ]
        if variant == "regressed":
            ranked = sorted(ranked)
        ranked = ranked[:k]
        rows[query["id"]] = {
            "ranked": ranked,
            "citations": ranked[:1],
            "latency_ms": (time.perf_counter_ns() - start) / 1e6,
        }
    return rows


def citation_evidence(ids, gold, ranked, citations, k):
    """Return deterministic, ID-only diagnostics with exclusive rejection reasons."""
    top = ranked[:k]
    top_ids = set(top)
    ranked_ids = set(ranked)
    supported = []
    unsupported = []
    for doc in citations:
        if doc not in ids:
            reason = "unknown_document"
        elif doc not in ranked_ids:
            reason = "not_retrieved"
        elif doc not in top_ids:
            reason = "below_top_k"
        elif doc not in gold:
            reason = "irrelevant_top_k"
        else:
            supported.append(doc)
            continue
        unsupported.append({"id": doc, "reason": reason})
    return {
        "top_k": top,
        "relevant_ids": sorted(gold),
        "missed_relevant_ids": sorted(gold - top_ids),
        "supported_citations": supported,
        "unsupported_citations": unsupported,
    }


def score(data, rows, k, audit=False):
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

    policy = access_policy(data)
    violations = {}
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
        if policy is not None:
            # Check the entire export, not just evaluated top-k. Even an
            # uncited unauthorized document may already have reached context.
            outside_ranked = [d for d in ranked if d not in policy[qid]]
            outside_citations = [d for d in citations if d not in policy[qid]]
            if outside_ranked or outside_citations:
                violations[qid] = {
                    "ranked": outside_ranked,
                    "citations": outside_citations,
                }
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
        if audit:
            evidence = citation_evidence(ids, gold, ranked, citations, k)
            if policy is not None:
                evidence["access_violations"] = violations.get(
                    qid, {"ranked": [], "citations": []}
                )
            per_query[qid]["evidence"] = evidence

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
    report = {
        "metrics": metrics,
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1] if len(times) == len(rows) else None,
        "queries": per_query,
    }
    if policy is not None:
        report["access_violations"] = violations
    return report


def query_declines(baseline, candidate):
    """Advisory local declines; aggregate tolerance still decides release."""
    declines = {}
    for qid, before in baseline["queries"].items():
        after = candidate["queries"][qid]
        reasons = [
            key for key in ("recall", "rr", "citation_hit", "abstained")
            if before[key] is not None and after[key] < before[key]
        ]
        if len(after["evidence"]["unsupported_citations"]) > len(
            before["evidence"]["unsupported_citations"]
        ):
            reasons.append("unsupported_citation_count")
        if reasons:
            declines[qid] = reasons
    return declines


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
    parser.add_argument("--audit", action="store_true",
                        help="Add query-level document ID evidence and advisory declines")
    args = parser.parse_args(argv)
    if args.k < 1 or not 0 <= args.max_drop <= 1:
        parser.error("k must be positive and max-drop must be between 0 and 1")

    try:
        read = lambda path: json.loads(path.read_text(encoding="utf-8"))
        data = read(args.fixture)
        baseline = score(data, read(args.baseline) if args.baseline else fixture_run(data, args.k, "baseline"),
                         args.k, audit=args.audit)
        variant = "regressed" if args.demo_regression else "baseline"
        candidate = score(data, read(args.candidate) if args.candidate else fixture_run(data, args.k, variant),
                          args.k, audit=args.audit)
        deltas = {key: candidate["metrics"][key] - value for key, value in baseline["metrics"].items()}
        failures = [key for key, delta in deltas.items() if delta < -args.max_drop - 1e-12]
        if candidate.get("access_violations"):
            # An absolute safety constraint: never waive this with max-drop,
            # even when the baseline exhibits the same access violation.
            failures.append("access_policy")
        report = {"passed": not failures, "k": args.k, "max_drop": args.max_drop, "baseline": baseline,
                  "candidate": candidate, "deltas": deltas, "failures": failures}
        if args.audit:
            report["query_declines"] = query_declines(baseline, candidate)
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
    if "access_violations" in candidate:
        print(f"\nAccess violations (query count): baseline {len(baseline['access_violations'])}, "
              f"candidate {len(candidate['access_violations'])}")
        for qid, violation in candidate["access_violations"].items():
            print(f"- {qid}: unauthorized ranking IDs {violation['ranked']}; "
                  f"unauthorized citation IDs {violation['citations']}")
    if args.audit:
        print("\nQuery audit (advisory; does not set release thresholds):")
        if not report["query_declines"]:
            print("- No local quality declines")
        for qid, reasons in report["query_declines"].items():
            print(f"- {qid}: {', '.join(reasons)}")
        print("Detailed ID evidence is available in the JSON report with --json.")
    if failures:
        print("\n" + ("Blocking checks: " if "access_policy" in failures else "Regressions: ")
              + ", ".join(failures))
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
