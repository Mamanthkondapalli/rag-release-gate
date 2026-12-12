# Example: blocked RAG release

Synthetic support fixture. The demo replaces relevance ranking with alphabetical order; these are not production metrics.

## Result: FAIL

| Metric | Baseline | Candidate | Change |
| --- | ---: | ---: | ---: |
| recall_at_k | 1.000 | 1.000 | +0.000 |
| mrr_at_k | 1.000 | 0.900 | -0.100 |
| citation_precision | 1.000 | 0.800 | -0.200 |
| citation_coverage | 1.000 | 0.800 | -0.200 |
| abstention_rate | 1.000 | 1.000 | +0.000 |


Regressions: mrr_at_k, citation_precision, citation_coverage
