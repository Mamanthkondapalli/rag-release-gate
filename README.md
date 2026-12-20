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

Start with the complete [baseline](examples/baseline.json) and [candidate](examples/candidate.json) exports for the six synthetic support questions:

```sh
python release_gate.py --k 3 --baseline examples/baseline.json \
    --candidate examples/candidate.json --json report.json
```

This intentionally exits `1`. Only q4 changes: the candidate still retrieves the correct document in the top three but cites the wrong one. Synthetic Recall@3 stays at 100% while citation precision and coverage fall from 100% to 80%. To see a passing run, use the baseline file on both sides.

For your own run, pass `--fixture your-fixture.json` and supply both exports. Each JSON object must contain exactly the query IDs in the fixture. List document IDs in retrieval order in `ranked` and list the IDs cited by the answer in `citations`. Use an empty `citations` list to represent abstention. `latency_ms` is optional.

Metrics: Recall@k, reciprocal rank, citation precision, citation coverage across answerable questions, and abstention on unanswerable questions. A citation is credited only if its ID is relevant in the evaluation set and appears in the top-k results. A default per-metric drop greater than five percentage points blocks the release; set `--max-drop` to change that. Exits: `0` pass, `1` regression, `2` invalid input. Latency p95 is informational.

The demo uses synthetic documents, lexical retrieval, and the top returned document as a stand-in citation. It does not call a model or measure whether generated statements are entailed by their sources. The fixture is a smoke test, not evidence of production quality.
