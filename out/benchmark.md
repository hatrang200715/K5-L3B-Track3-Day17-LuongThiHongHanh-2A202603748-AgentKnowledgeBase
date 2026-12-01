# Benchmark results

25 questions · generator = MODEL_STRONG (`gpt-4o`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 2 / 10 · fast 0.1 / 0.5

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 24% | 0% | 2.40 | 1.0 | 52 / 87 | 0.0010 | 0 |
| flat | 84% | 93% | 2.19 | 1.0 | 1000 / 58 | 0.0026 | 0 |
| agentic | 90% | 92% | 3.45 | 2.2 | 1853 / 93 | 0.0022 | 0 |
| wiki | 62% | 84% | 1.43 | 1.0 | 938 / 31 | 0.0022 | 0 |
| graph | 78% | 30% | 1.56 | 1.0 | 1688 / 46 | 0.0038 | 0 |
| hybrid | 92% | 94% | 1.89 | 1.0 | 2117 / 65 | 0.0049 | 0 |

## Accuracy by question type

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 25% | 75% | 100% | 0% | 50% | 75% |
| conflict (n=1) | 50% | 50% | 50% | 100% | 50% | 50% |
| cross_component (n=3) | 17% | 100% | 100% | 100% | 67% | 100% |
| multi_hop (n=4) | 12% | 50% | 62% | 38% | 62% | 100% |
| single_hop (n=13) | 23% | 92% | 96% | 62% | 88% | 92% |
| unanswerable (n=2) | 50% | 100% | 100% | 100% | 100% | 100% |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| wiki | 22 | 65398 / 10916 | 103.2 | 0.24 |
| graph | 110 | 139053 / 66110 | 482.0 | 0.9392 |

## Per-question scores

| id | type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|---|
| q01 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q02 | single_hop | 0.0 | 0.5 | 1.0 | 0.5 | 1.0 | 1.0 |
| q03 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| q04 | single_hop | 0.5 | 1.0 | 1.0 | 0.0 | 0.5 | 1.0 |
| q05 | single_hop | 0.5 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q06 | multi_hop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 |
| q07 | aggregation | 0.0 | 0.5 | 1.0 | 0.0 | 0.0 | 0.5 |
| q08 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q09 | cross_component | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q10 | cross_component | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q11 | conflict | 0.5 | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 |
| q12 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 0.5 |
| q13 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q14 | cross_component | 0.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| q15 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q16 | single_hop | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 |
| q17 | multi_hop | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 | 1.0 |
| q18 | multi_hop | 0.0 | 0.0 | 0.5 | 0.5 | 1.0 | 1.0 |
| q19 | single_hop | 0.5 | 0.5 | 0.5 | 1.0 | 1.0 | 1.0 |
| q20 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q21 | aggregation | 0.5 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q22 | single_hop | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q23 | multi_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q24 | unanswerable | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q25 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.
