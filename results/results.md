# Benchmark results

Corpus: 14 public Infineon PDFs, 353 pages (first 30 pages per document). Questions: 82 (70 answerable + 12 unanswerable); answerable split into 36 tuning / 34 held-out (split by document).

All numbers below are page-level retrieval over the WHOLE corpus (a question must find the right page among 353). R@k = fraction of questions with a gold page in the top k. Held-out is what to quote; tuning-split numbers are shown because weights were fitted there.

| System | Held-out R@1 | R@3 | R@5 | MRR [95% CI] | Δ MRR vs award (paired, 95% CI) | Tune MRR | All-Q MRR | ms/query |
|---|---|---|---|---|---|---|---|---|
| A0 award: OCR+MiniLM / CLIP 50-50 | 0.235 | 0.324 | 0.500 | 0.353 [0.23, 0.49] | +0.000 [+0.00, +0.00] | 0.375 | 0.364 | 161.1 |
| A1 text-only (OCR+MiniLM) | 0.471 | 0.706 | 0.706 | 0.607 [0.47, 0.74] | +0.254 [+0.12, +0.39] | 0.609 | 0.608 | 32.6 |
| A2 image-only (CLIP) | 0.059 | 0.147 | 0.147 | 0.117 [0.04, 0.21] | -0.236 [-0.34, -0.15] | 0.020 | 0.067 | 128.5 |
| A3 fused text=0.2/image=0.8 | 0.088 | 0.176 | 0.206 | 0.161 [0.07, 0.27] | -0.193 [-0.28, -0.12] | 0.072 | 0.115 | 161.1 |
| A3 fused text=0.3/image=0.7 | 0.118 | 0.176 | 0.235 | 0.199 [0.10, 0.31] | -0.154 [-0.23, -0.09] | 0.150 | 0.174 | 161.1 |
| A3 fused text=0.7/image=0.3 | 0.294 | 0.676 | 0.735 | 0.492 [0.38, 0.62] | +0.139 [+0.05, +0.24] | 0.536 | 0.515 | 161.1 |
| A3 fused text=0.8/image=0.2 | 0.441 | 0.706 | 0.735 | 0.583 [0.45, 0.72] | +0.230 [+0.11, +0.36] | 0.598 | 0.591 | 161.1 |
| B1 BM25 on OCR text | 0.676 | 0.794 | 0.882 | 0.756 [0.63, 0.87] | +0.402 [+0.25, +0.55] | 0.735 | 0.745 | 8.0 |
| B2 BM25 on PDF text layer | 0.765 | 0.912 | 0.941 | 0.852 [0.75, 0.94] | +0.499 [+0.37, +0.63] | 0.814 | 0.833 | 7.9 |
| B3 BM25 on layer + table rows | 0.824 | 0.912 | 0.941 | 0.881 [0.78, 0.96] | +0.527 [+0.40, +0.66] | 0.825 | 0.852 | 7.7 |
| B4 BM25 on layer + OCR | 0.853 | 0.941 | 0.941 | 0.905 [0.81, 0.97] | +0.551 [+0.42, +0.68] | 0.867 | 0.885 | 8.6 |
| B5 MiniLM page-level on text layer | 0.500 | 0.618 | 0.735 | 0.611 [0.47, 0.75] | +0.257 [+0.12, +0.40] | 0.694 | 0.654 | 32.6 |
| B6 MiniLM chunk-level (layer+OCR) | 0.588 | 0.765 | 0.794 | 0.702 [0.58, 0.83] | +0.349 [+0.21, +0.49] | 0.689 | 0.695 | 33.1 |
| C1 RRF(BM25, MiniLM chunks) | 0.735 | 0.971 | 1.000 | 0.836 [0.74, 0.92] | +0.482 [+0.35, +0.61] | 0.858 | 0.847 | 41.7 |
| C2 RRF(BM25, MiniLM chunks, CLIP) | 0.412 | 0.647 | 0.765 | 0.562 [0.44, 0.70] | +0.209 [+0.12, +0.31] | 0.429 | 0.494 | 170.3 |
| C3 weighted BM25/MiniLM w=0.6/0.4 (tuned) | 0.824 | 0.971 | 0.971 | 0.896 [0.81, 0.97] | +0.542 [+0.41, +0.67] | 0.874 | 0.884 | 41.7 |
| C4 weighted BM25/MiniLM/CLIP w=0.6/0.3/0.1 (tuned) | 0.735 | 0.941 | 0.971 | 0.843 [0.75, 0.93] | +0.490 [+0.37, +0.61] | 0.884 | 0.865 | 170.3 |
| D1 routed weights per query type | 0.735 | 0.971 | 0.971 | 0.853 [0.77, 0.93] | +0.499 [+0.38, +0.62] | 0.888 | 0.871 | 170.3 |
| E1 hybrid + cross-encoder re-rank (top-20) | 0.824 | 0.912 | 0.971 | 0.887 [0.80, 0.96] | +0.534 [+0.40, +0.67] | 0.807 | 0.846 | 2385.5 |
| E2 hybrid + CE, RRF-combined with hybrid rank | 0.765 | 1.000 | 1.000 | 0.877 [0.80, 0.95] | +0.524 [+0.40, +0.65] | 0.850 | 0.863 | 2385.5 |

## Per question type (all answerable questions; held-out only in results.json)

| System | text R@3 | table R@3 | figure R@3 | text MRR | table MRR | figure MRR |
|---|---|---|---|---|---|---|
| A0 award: OCR+MiniLM / CLIP 50-50 | 0.353 | 0.150 | 0.562 | 0.366 | 0.153 | 0.626 |
| A1 text-only (OCR+MiniLM) | 0.765 | 0.650 | 0.688 | 0.626 | 0.576 | 0.611 |
| A2 image-only (CLIP) | 0.059 | 0.000 | 0.188 | 0.066 | 0.007 | 0.147 |
| A3 fused text=0.2/image=0.8 | 0.118 | 0.000 | 0.250 | 0.120 | 0.022 | 0.221 |
| A3 fused text=0.3/image=0.7 | 0.147 | 0.000 | 0.500 | 0.154 | 0.043 | 0.381 |
| A3 fused text=0.7/image=0.3 | 0.676 | 0.550 | 0.750 | 0.553 | 0.394 | 0.583 |
| A3 fused text=0.8/image=0.2 | 0.735 | 0.600 | 0.750 | 0.631 | 0.521 | 0.592 |
| B1 BM25 on OCR text | 0.824 | 0.700 | 0.812 | 0.831 | 0.624 | 0.713 |
| B2 BM25 on PDF text layer | 0.912 | 0.850 | 0.875 | 0.876 | 0.760 | 0.832 |
| B3 BM25 on layer + table rows | 0.912 | 0.800 | 0.875 | 0.876 | 0.828 | 0.832 |
| B4 BM25 on layer + OCR | 0.912 | 0.900 | 0.938 | 0.921 | 0.830 | 0.878 |
| B5 MiniLM page-level on text layer | 0.765 | 0.600 | 0.750 | 0.655 | 0.576 | 0.748 |
| B6 MiniLM chunk-level (layer+OCR) | 0.824 | 0.700 | 0.812 | 0.778 | 0.594 | 0.646 |
| C1 RRF(BM25, MiniLM chunks) | 0.882 | 0.950 | 0.938 | 0.866 | 0.838 | 0.818 |
| C2 RRF(BM25, MiniLM chunks, CLIP) | 0.559 | 0.350 | 0.875 | 0.481 | 0.342 | 0.710 |
| C3 weighted BM25/MiniLM w=0.6/0.4 (tuned) | 0.912 | 0.950 | 0.938 | 0.912 | 0.892 | 0.816 |
| C4 weighted BM25/MiniLM/CLIP w=0.6/0.3/0.1 (tuned) | 0.912 | 0.900 | 0.938 | 0.892 | 0.832 | 0.847 |
| D1 routed weights per query type | 0.912 | 0.950 | 0.938 | 0.878 | 0.850 | 0.883 |
| E1 hybrid + cross-encoder re-rank (top-20) | 0.941 | 0.800 | 0.875 | 0.938 | 0.775 | 0.740 |
| E2 hybrid + CE, RRF-combined with hybrid rank | 0.941 | 0.950 | 0.938 | 0.903 | 0.831 | 0.819 |

Questions per type (all splits): {'text': 34, 'table': 20, 'figure': 16}

## Abstention signals (answerable vs unanswerable)

Threshold chosen on the tuning split; AUROC / kept / refused on held-out.

| Signal | thr | tune bal.acc | held-out AUROC | answerable kept | unanswerable refused | n unans. held-out |
|---|---|---|---|---|---|---|
| ce_top_logit | 3.5642 | 0.972 | 0.99 | 1.0 | 0.833 | 6 |
| dense_chunk_top_cos | 0.5887 | 0.861 | 0.877 | 0.824 | 0.833 | 6 |
| bm25_top_norm | 1.9769 | 0.722 | 0.873 | 0.765 | 0.833 | 6 |

## Latency components (mean ms per query, CPU)

```
{
 "clip_encode": 127.86,
 "minilm_encode": 32.46,
 "clip_dot": 0.68,
 "dense_page_dot": 0.13,
 "dense_chunk_dot": 0.66,
 "bm25_ocr": 8.04,
 "bm25_layer": 7.88,
 "bm25_merged": 8.6,
 "bm25_layer_tables": 7.65,
 "ce_rerank": 2215.24
}
```

EasyOCR indexing cost: 56.79 s/page (mean, measured while the CPU was heavily loaded by other jobs; not a representative speed). PDF text layer extraction is ~milliseconds/page.

Tuned weights: {"C3": [0.6000000000000001, 0.4], "C4": [0.6000000000000001, 0.30000000000000004, 0.1], "routed": {"visual": [0.30000000000000004, 0.2, 0.5], "table": [0.5, 0.4, 0.1], "text": [0.6000000000000001, 0.30000000000000004, 0.1]}}
