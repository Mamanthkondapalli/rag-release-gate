# RAG Release Gate

An offline CI check that compares two retrieval runs on the same labeled questions. It catches changes that lower retrieval quality or replace supported citations with unsupported ones.

[Try the interactive Release Lab](https://mamanthkondapalli.github.io/#release-lab) to see how a ranking change can return the right document in the top three but cite the wrong one.

## Try it

Requires Python 3.10+; no packages, accounts, or keys.

```sh
python -m unittest -v
python release_gate.py --json release-report.json
python release_gate.py --demo-regression
```

The third command intentionally exits 1. It sorts retrieved document IDs alphabetically rather than by relevance. The default demo compares the same lexical retrieval method on both sides and exits 0.

The [passing GitHub Actions run](https://github.com/Mamanthkondapalli/rag-release-gate/actions/runs/49120978005) runs the unit tests and reproduces all three synthetic Lab cases at `--k 3` (the CLI defaults to 2): unchanged retrieval, alphabetical ranking, and an unsupported citation on an unanswerable query. The workflow also checks two tolerance settings and saves the JSON and Markdown reports.

See the [sample blocked-release report](examples/blocked-release.md) for the regression this gate detects.

## Plug in a RAG system

Replace the synthetic support corpus and labeled questions in `fixtures/support.json` with a representative evaluation set. Export baseline and candidate runs as JSON objects keyed by every query ID. For example, one row looks like this:

```json
{
  "q1": {
    "ranked": ["account", "billing"],
    "citations": ["account"],
    "latency_ms": 12.5
  }
}
```

```sh
python release_gate.py --fixture fixtures/support.json \
    --baseline baseline.json --candidate candidate.json --json report.json
```

Metrics: Recall@k, reciprocal rank, citation precision, citation coverage across answerable questions, and abstention on unanswerable questions. A citation is credited only if its ID is relevant in the evaluation set and appears in the top-k results. A default per-metric drop greater than five percentage points blocks the release; set `--max-drop` to change that. Exits: `0` pass, `1` regression, `2` invalid input. Latency p95 is informational.

The demo uses synthetic documents, lexical retrieval, and the top returned document as a stand-in citation. It does not call a model or measure whether generated statements are entailed by their sources. The fixture is a smoke test, not evidence of production quality.
