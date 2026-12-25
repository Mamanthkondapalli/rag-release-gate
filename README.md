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

## Optional document access policy (synthetic example)

For a customer-facing RAG deployment, a quality score alone cannot detect a
cross-tenant document leak. Add an `allowed_docs` list to **every** fixture
query to opt in. Relevant IDs must be allowed, and all allowlist IDs must
exist in the fixture. An empty list is valid for an unanswerable query.
Omit this field from every query for the original unrestricted benchmark.

```sh
python release_gate.py --fixture fixtures/access-policy.json --k 1 \
  --baseline examples/access-baseline.json \
  --candidate examples/access-candidate.json --max-drop 1 --json access-report.json
```

The synthetic candidate retrieves a forbidden Tenant B document below top-1
for a Tenant A question, while its top result and citation remain correct.
All five quality deltas are zero, but the command exits **1** because the
candidate violates the explicit access policy. Use the baseline export for
both runs to reproduce a pass.

The optional policy checks **all exported rankings and citations**, not only
top-k. JSON reports identify violating query IDs and document IDs in
`baseline.access_violations` and `candidate.access_violations`. Any candidate
violation adds `access_policy` to `failures` and blocks release regardless of
`--max-drop`, even if the baseline had the same violation. A clean candidate
may pass against a leaking baseline. Invalid policy fixtures exit 2.

This is a deterministic, offline check of exported IDs against supplied
allowlists. It does not implement authentication, verify whether a live
retriever enforces access controls, or detect text leakage not represented
in the export. Use synthetic or non-sensitive IDs in CI artifacts.

## Diagnose a blocked release

Add `--audit` to a comparison to surface query-level evidence instead of
investigating aggregate metrics alone:

```sh
python release_gate.py --k 3 --baseline examples/baseline.json \
    --candidate examples/candidate.json --audit --json audit-report.json
```

The documented synthetic regression exits **1**. The audit identifies q4:
the expected `export` document fell from rank 1 to 2, and the answer cited
`deletion` instead. All relevant IDs still appear in top-3.

With `--audit`, each run's query result gains `evidence`: top-k retrieval
order, relevant and missed relevant IDs, supported citations and unsupported
citations with one reason per ID. Reasons are checked in order: unknown
document, known but not retrieved, retrieved below k, or irrelevant within
top-k. For policy fixtures it also includes that query's unauthorized ranked
or cited IDs (including rankings beyond k).

The top-level `query_declines` flags lower per-query recall, reciprocal rank
(`rr`), lost citation hit or abstention, or an increased count of unsupported
citations. These are advisory signals, not extra release thresholds. A
candidate can pass aggregate tolerance despite a local decline, but an
access-policy violation still blocks as before. No audit flag means no
additional JSON fields or output. Gate exits and comparison metrics do not
change with the flag.

Audit retains IDs only, never raw question or document text. Use opaque,
non-sensitive IDs and treat exported reports as potentially sensitive;
the audit does not judge claim entailment or implement live authorization.
