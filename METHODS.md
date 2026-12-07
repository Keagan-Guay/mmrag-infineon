# METHODS and limits (post-award extensions)

Everything here concerns the work in `mmrag_ext/`, `benchmark/`, `results/` and `project.py`.
The award-winning code in `v1_award_version/` was not changed (`python project.py verify-v1`).

## What is measured

**Task:** page-level retrieval. Given a question, rank every page of a corpus; a question is a hit at k
if a gold page is in the top k. Reported: Recall@1/3/5 (R@k) and mean reciprocal rank (MRR).
**Not measured:** answer quality. No LLM judge was run for the extensions (no Groq key and no Ollama model were
available in the build environment), so nothing in this repository claims an answer-quality number for either version.

## Corpus

14 public Infineon PDFs (4 datasheets, 9 application notes, 1 slide deck), first 30 pages of each, 353 pages.
URLs and SHA-256 hashes are in `benchmark/sources.json`; `python project.py fetch` downloads and verifies them.
The PDFs are Infineon copyright, are free to download without login, and are **not** redistributed here.
All 353 pages are indexed together, so a question must find its page among 353 pages from 14 documents
(the award evaluation retrieved among the pages of one 5-page document, where "top 3" covers more than half the corpus).

## Questions

82 questions: 70 answerable (34 text, 20 table, 16 figure) + 12 unanswerable. They were drafted by an AI assistant (Claude) from the extracted text of the cited pages and have not yet been independently checked by a person
(`benchmark/build_questions.py`); gold = one PDF page each. Split **by document**: 7 documents / 36 questions
for tuning, 7 other documents / 34 questions held out. Weights, thresholds and the choice of "best hybrid" use the tuning split only;
the held-out split is only used to report. 'Figure' questions are answered by a figure/diagram/plot on the page; 'table'
by a parameter table; 'text' by prose. Unanswerable questions were checked for absence of the key terms in the text layer
(boilerplate such as "no warranty" appears in legal notices, so "warranty period" is a deliberately hard negative).

## Systems

| Id | What |
|---|---|
| A0 | Award retrieval: EasyOCR text -> multi-qa-MiniLM (whole page) + CLIP ViT-B/32 page image, min-max scaled, 50/50. Same models, same 150 dpi rasterisation, same OCR confidence cut-off (0.5) and same scaling formula as `v1_award_version/backend.py` (a unit test pins the formula to the v1 source). **Without the Groq page captions** because no key was available: the award system adds a vision-LLM caption for pages with fewer than 150 words or many numbers. A0 is therefore the award *retrieval path minus captions*, not a re-run of the full award pipeline. |
| A1-A3 | Ablations of A0: text only, image only, fusion weights 0.2/0.3/0.7/0.8. |
| B1-B6 | Text sources and baselines: BM25 on OCR; on the PDF text layer; layer + table rows from PyMuPDF `find_tables`; layer + OCR; MiniLM on whole-page layer text; MiniLM on 90-word chunks (max-pooled to the page). |
| C1-C4 | Hybrids: reciprocal-rank fusion (k=60); weighted min-max fusion with weights grid-searched on the tuning split (step 0.1, objective MRR). |
| D1 | Rule-based query router (visual / table / text) with weights tuned per class on the tuning split (falls back to global weights if a class has fewer than 8 tuning questions). |
| E1-E2 | Cross-encoder (`ms-marco-MiniLM-L-6-v2`) re-ranking of the top 20 of the best hybrid, alone (E1) or RRF-combined with the hybrid rank (E2). |

BM25 is implemented in `mmrag_ext/scoring.py` (k1 1.5, b 0.75); tokenisation splits numbers and letter runs.

## Uncertainty

Held-out MRR has a 95% bootstrap CI over questions (2000 resamples), and differences to A0 use a paired bootstrap.
With 34 held-out questions, differences below about 0.05-0.10 MRR between two extended systems are **not** distinguishable
from noise; only large gaps (such as award vs. extended) are.

## Known limits and biases

1. **Question-writer bias.** Questions were drafted by an AI assistant looking at the text layer, so they share vocabulary with the
   page text. This favours lexical (BM25) and text-layer methods over CLIP, and probably inflates all absolute numbers
   relative to questions real engineers would ask. Treat the *ordering* of systems as more reliable than the absolute values.
2. **Small benchmark.** 70 answerable questions, 14 documents, 30 pages each at most. Not "50+ datasheets". No claim is made about
   documents outside this corpus, about scanned (image-only) PDFs, or about non-English documents.
   Pages 31+ of the long documents (e.g. XMC4700, 129 pages) are not indexed.
3. **Born-digital PDFs only.** The extensions' biggest gain comes from reading the PDF text layer, which is only available for born-digital PDFs.
   For scans the OCR path (A0/B1/B4) is the only option.
4. **Text-layer quality varies.** For example the IPDQ60R016CM8 datasheet's text layer has no spaces between words, which hurts word-based search on that file.
5. **Latency** was measured on a shared 8-core CPU machine with other jobs running; absolute milliseconds are inflated and noisy.
   Compare systems, not absolute values. Indexing cost (EasyOCR) is reported separately.
6. The demo uses system C4 (best tuning-split MRR), which was not the best system on held-out; see README. **Abstention** is evaluated on only 6 + 6 unanswerable questions; the threshold is tuned on 6. Treat as a demonstration, not a validated feature.
7. **Faithfulness check** (`scoring.faithfulness_check`) is rule-based and narrow: every number in an answer must also appear in the retrieved text.
   It does not verify reasoning, units, or non-numeric claims. It is unit-tested but not evaluated on real LLM outputs.
8. **Not re-run:** the award evaluation (16 questions, one document, Ollama llama3.1:8b judge). No scores from it are quoted here, and they would not be comparable to the numbers here.
9. A hash mismatch from `fetch` means Infineon published a new revision; page-level gold may then be wrong.
