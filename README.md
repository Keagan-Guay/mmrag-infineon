# Multimodal RAG over technical PDFs (Infineon theme)

This repository holds two things, kept separate on purpose:

1. **The award-winning system** (frozen in [`v1_award_version/`](v1_award_version/)), which won the
   Credit Bureau Singapore Data and Business Analytics Project Award 2026.
2. **Extensions made after the award** (`mmrag_ext/`, `benchmark/`, `results/`, `project.py`).
   **These were not part of the award submission.**

## 1. The award-winning system, as it was

A search-and-answer tool for technical PDFs and slides:

- Each page is rendered to an image (150 dpi). EasyOCR extracts its text (CPU, English).
- Pages with little text or many numbers also get a caption written by a Groq vision model, appended to the text.
- Two encoders: `multi-qa-MiniLM-L6-cos-v1` on the page text and CLIP ViT-B/32 on the page image.
- At query time both similarity scores are min-max scaled and fused **50/50**; the **top 3** pages are returned.
- Those page images and their text go to Groq LLaMA-4-Scout (vision), which writes the answer.
- Streamlit front end (`app.py`).

Retrieval runs locally on CPU; captioning and answering call the Groq API.

**How it was evaluated then** (`evaluate.py`): a tiered golden set of 16 questions (direct text, visual read,
multi-slide, stress) whose gold pages all come from **one document** (an Infineon acquisition presentation), with answers
judged by a local `llama3.1:8b` through Ollama. That evaluation says nothing about behaviour on a larger library of datasheets.

The top-level `app.py`, `backend.py` and `evaluate.py` are the same award files, kept so `streamlit run app.py` still works.
`python project.py verify-v1` checks that the frozen copy has not been edited.

## 2. Extensions after the award (December 2026)

### What was added

- A reproducible **multi-document benchmark**: 14 public Infineon PDFs (4 datasheets, 9 application notes, 1 slide deck),
  353 pages, 82 questions drafted with an AI assistant from the page text (70 answerable with a gold page, 12 unanswerable), split by document into tuning and held-out sets.
- Ablations and alternatives for retrieval: BM25, PDF text layer, chunked embeddings, rank and score fusion, tuned weights,
  query-type routing, cross-encoder re-ranking.
- A command-line demo with page and region citations, abstention, and a narrow number-checking faithfulness test.
- Unit tests that need no models, pinned dependencies (`requirements-ext.txt`), a hash-verified download script, [METHODS.md](METHODS.md).

### Measured result (held-out: 34 questions, each searching all 353 pages)

| Retrieval system | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| Award retrieval path (OCR + MiniLM + CLIP, 50/50, no captions) | 0.235 | 0.324 | 0.500 | 0.353 |
| **Extended** (BM25 + chunked MiniLM + CLIP, weights 0.6 / 0.3 / 0.1) | **0.735** | **0.941** | **0.971** | **0.843** |

MRR difference +0.49 (paired bootstrap 95% CI +0.37 to +0.61). The extended system ranked the gold page higher on 26 of the
34 held-out questions, the same on 8 and lower on none. The extended system shown is the one with the best **tuning-split** score;
it was not picked by looking at held-out results.

Read this with two caveats. The award baseline here runs **without its Groq page captions** (no key was available for the
benchmark), so it is not a re-run of the full award pipeline. And the questions were drafted with an AI assistant from the PDFs' text and not yet independently checked,
which favours word-matching and text-layer methods ([METHODS.md](METHODS.md)).

### Where the improvement comes from

| Step (held-out MRR) | MRR |
|---|---|
| Award path, 50/50 | 0.353 |
| Same models, image signal dropped (OCR text + MiniLM only) | 0.607 |
| BM25 keyword search on the same OCR text | 0.756 |
| BM25 on the PDF's own text layer | 0.852 |
| BM25 on text layer + OCR | 0.905 |

### What did not help (negative results)

- **CLIP page-image retrieval was weak on this corpus** (MRR 0.12 alone). Giving it half the weight pulled the fused score
  well below text alone. On the 16 figure questions it also did not rescue the award fusion (MRR 0.63 for 50/50 against 0.88 for BM25 on text + OCR).
- **The extended system is not clearly better than simple BM25.** BM25 on text layer + OCR (0.905) and BM25 + MiniLM without CLIP
  (0.896) both scored higher on held-out than the selected system (0.843). With 34 questions these differences are within noise,
  but the evidence does not show that the neural parts add much here. It also needs ~9 ms per query against ~170 ms.
- **Cross-encoder re-ranking** gave no consistent gain (held-out 0.88-0.89, lower on the tuning split) and cost about 2 s per query on CPU.
- **Query-type routing** made no meaningful difference (0.853 against 0.843).
- **Appending extracted table rows** changed little (0.881 against 0.852).
- **Rank fusion including CLIP** was clearly worse than without it (0.562 against 0.836).

Full tables, per-question-type results, latency and confidence intervals: [results/results.md](results/results.md).

### Abstention and faithfulness

Refusing when the cross-encoder's best score is below a threshold set on the tuning split kept all 34 held-out answerable
questions and refused 5 of 6 unanswerable ones. Six questions is far too few to call this validated.
The faithfulness check only confirms that numbers in a generated answer appear in the retrieved text; it has unit tests
but has **not** been evaluated on real model answers. **Answer quality was not measured.**

### Why these design choices

- *Page-level ground truth*: it can be checked by hand and needs no LLM judge.
- *Split by document*: weights tuned on some documents are tested on documents they never saw.
- *Min-max weighted fusion*: the same formula as the award system, so changes in results come from the signals and weights.
- *Text layer plus OCR*: the text layer is exact for born-digital PDFs; OCR covers text drawn inside images.

## Run it

```powershell
pip install -r requirements-ext.txt
```
```powershell
python project.py test
```
```powershell
python project.py fetch
```
```powershell
python project.py eval
```
```powershell
python project.py demo "What is the gate threshold voltage range of the IPT012N08N5?"
```

`test` needs only NumPy. `eval` runs OCR on 353 pages on first use, which takes hours on a busy CPU (results are cached;
set `MMRAG_CACHE` to move the cache). `demo --llm` and the original app need `GROQ_API_KEY` set in the environment;
no key is stored in this repository.

The benchmark PDFs are copyright Infineon Technologies AG. They are downloaded from Infineon's site by `fetch` and are not
included in this repository. If Infineon publishes a new revision, the hash check will say so.

## Layout

| Path | Contents |
|---|---|
| `v1_award_version/` | Frozen award code and its original README |
| `app.py`, `backend.py`, `evaluate.py`, `requirements.txt` | The award files (unchanged) |
| `mmrag_ext/` | Extensions: corpus, index, scoring, benchmark, cited answers |
| `benchmark/` | Source URLs and hashes, questions |
| `results/` | Benchmark outputs |
| `tests/`, `project.py`, `METHODS.md` | Tests, entry point, methods and limits |
