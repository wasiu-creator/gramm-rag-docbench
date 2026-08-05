# GraMM-RAG — DocBench End-to-End

Self-contained benchmark folder for running **GraMM-RAG** (Graph-augmented
Multimodal RAG with Reward-Based Self-Healing Retrieval) on
[**DocBench**](https://github.com/Anni-Zou/DocBench).

| | DocBench |
|---|---|
| Questions | 1,102 |
| Documents | 229 PDFs (5 domains: academic, finance, government, laws, news) |
| Parsing | MinerU (`magic-pdf`) |
| Question types | text-only, multimodal-t (table), multimodal-f (figure), meta-data, unanswerable |
| Evidence GT | free-text `evidence` quote (**no page numbers**) |
| Generator | **Qwen2.5-VL-72B-Instruct** (vision, Together.ai) |
| Primary metric | **GPT-4 judge accuracy** (`gpt-4-0125-preview`, official DocBench protocol), overall + per-type |
| Retrieval metric | **Quote-Recall@k** (did retrieval surface the page holding the evidence quote?) |
| Auxiliary metrics | ANLS, token-F1, exact-match |

## Pipeline alignment

This notebook mirrors the **executed/proven MP-DocVQA pipeline** — the only
GraMM-RAG benchmark that has been run end-to-end — so DocBench results merge
cleanly into the joint cross-benchmark dissertation. It carries the same proven
levers (Phase 0):

| Lever | What it does |
|---|---|
| `USE_CROSS_ENCODER=True` | Cross-encoder precision rerank stage on the candidate pool |
| `HYBRID_FUSION` | Fuse graph/self-healing candidates with FAISS top-k before rerank |
| `GRAPH_PAGE_GUIDE` | 2-page context = cross-encoder best page + graph retriever's best page |
| `ROUTE_ALL_HYBRID` | Graph-augment every question (router decision still logged) |
| `SELF_HEAL_GENERATION` | Verify the answer's evidence is in-context (quote overlap); retry once on the graph page if not |
| `RUN_CONFIG` | Config-aware result caching — cached JSON is reused only if its stamped config matches (kills the stale-cache trap) |

Phase 10 carries the full proven analysis suite: **paired bootstrap** (1,000
resamples — the statistical verdict), **conversion funnel** (retrieval vs
extraction headroom), forest-plot CIs, correlation matrix, paired scatter with
covariance decomposition, and a difficulty breakdown by document length. It
writes `summary_docbench.json`, `analysis_docbench.json`, and
`analysis_extended_docbench.json` for the joint analysis.

## What differs from the MP-DocVQA notebook

DocBench provides **no page-level evidence** — only a free-text `evidence` quote.
That drives four adaptations:

1. **Retrieval metric = quote-recall@k**, not APPA. We fuzzy-match the gold
   evidence quote against the retrieved pages' text. The same overlap is the
   **weak supervision** for HGT training positives (Phase 5) — nodes whose text
   covers the evidence quote become the InfoNCE positive.
2. **Router labels come from the question `type`** (multimodal → HYBRID,
   long/abstractive → GRAPH, meta-data/text-only factoid → VECTOR), since there
   are no evidence-page spans to key on.
3. **Official metric = GPT-4 judge** (`compute_judge_accuracy` in
   `src/evaluation/metrics.py`), a faithful port of DocBench's `evaluate.py` +
   `evaluation_prompt.txt`. Reported overall and per question-type. ANLS/F1 are
   kept as free, deterministic auxiliary signals.
4. **Self-healing generation verifies against the evidence quote**, not an
   EVIDENCE/ANSWER prompt scaffold. If the gold evidence quote is not covered by
   the context (quote-overlap < `QUOTE_MIN_OVERLAP`), the model retries once on
   the graph's page. It is **skipped for unanswerable questions** — DocBench's
   ~11% correctly-unanswerable questions need abstention, so DocBench keeps its
   own abstention-friendly prompt (no forced verbatim-answer scaffold).

The generator is **Qwen2.5-VL-72B-Instruct**. MP-DocVQA used Llama-3.3-70B only
because Qwen-VL was not on Together.ai serverless at that time and MP-DocVQA is
text-only anyway; Qwen-VL is now serverless-available and DocBench's ~28%
table/figure questions benefit from vision. Selected answer pages are rendered to
images (PyMuPDF) and passed to the VLM.

## Data layout expected

```
gramm-rag/data/docbench/data/
  0/    P19-1598.pdf   0_qa.jsonl
  1/    ...            1_qa.jsonl
  ...
  228/  ...            228_qa.jsonl
```
Each `{id}_qa.jsonl` line: `{"question","answer","type","evidence"}`.

## Quick start (local, CPU or single GPU)

```bash
cp .env.example .env          # add TOGETHER_API_KEY + OPENAI_API_KEY
python gen_notebook.py        # regenerate docbench_e2e.ipynb from the generator
python _check.py              # syntax-check all code cells
jupyter lab                   # open docbench_e2e.ipynb and Run All
```

**Pilot vs full run:** `N_PILOT = 100` (Phase 0) runs a fast smoke-test on a
random 100-question subset. Set `N_PILOT = None` for the full 1,102-question run
(trains the DeBERTa router; ~3–6 h on an A100).

To skip the paid GPT-4 judge (ANLS/F1 only), set `RUN_JUDGE = False`.
To disable page-image rendering (text-only prompts), set `USE_PAGE_IMAGES = False`.

## Docker (GPU)

```bash
cp .env.example .env
# Put the DocBench dataset under ./data_volume/  (the {id}/ folders)
docker compose --env-file .env up -d --build
# Jupyter Lab → http://<host>:8888  (no token)
```

**Running on JetStream2?** Follow the step-by-step
[`JETSTREAM2_PUNCHLIST.md`](JETSTREAM2_PUNCHLIST.md) — provision → data transfer →
keys → build → execute → collect results → shut down.

## IMPORTANT: the notebook is GENERATED

Never hand-edit `docbench_e2e.ipynb`. Edit `gen_notebook.py`, then
`python gen_notebook.py`. After regenerating, **close & reopen the `.ipynb` tab
and restart the kernel** (VS Code / Jupyter does not auto-reload).

## Headless long run

```bash
python -m nbconvert --to notebook --execute --allow-errors \
  --ExecutePreprocessor.timeout=-1 \
  --output docbench_e2e_executed.ipynb docbench_e2e.ipynb
```

## Clear stale results before a re-run

```bash
rm -f results/*.json
# For a fresh full run also clear the trained models:
rm -rf results/models/hgt_docbench results/models/router_docbench results/models/reward_docbench.json
```
Result JSONs are skipped-if-present (delete to force recompute). The FAISS index
is built in memory each run (no stale-index trap).
