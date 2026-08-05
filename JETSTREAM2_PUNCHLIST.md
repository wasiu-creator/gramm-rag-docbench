# DocBench on JetStream2 — Execution Punch List

Step-by-step runbook to execute the GraMM-RAG DocBench pilot (and full run) on a
JetStream2 GPU instance. Mirrors the path that executed MP-DocVQA.

Repo: `wasiu-creator/gramm-rag-docbench` (flat layout — `src/` sits beside the
notebook at repo root). Notebook is **generated**: edit `gen_notebook.py`, then
`python gen_notebook.py` — never hand-edit `docbench_e2e.ipynb`.

---

## 0. Provision the instance

- [ ] Launch a JetStream2 **GPU** flavor (`g3.large` / A100 40 GB is ample;
      the E5-Mistral-7B 4-bit generator needs ~4 GB, SigLIP ~1.5 GB, HGT/router
      tiny — 16 GB VRAM is the floor).
- [ ] Image: an Ubuntu 22.04 + NVIDIA-driver base, or the JetStream2 "Ubuntu 22
      + CUDA/Docker" featured image.
- [ ] Confirm the GPU is visible: `nvidia-smi`.
- [ ] Confirm Docker + the NVIDIA container runtime:
      `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`
      (if this fails, install `nvidia-container-toolkit` and
      `sudo systemctl restart docker`).

## 1. Get the code

```bash
git clone https://github.com/wasiu-creator/gramm-rag-docbench.git
cd gramm-rag-docbench
```

## 2. Get the DocBench data (NOT in git — too large)

The dataset is the numbered-folder tree from https://github.com/Anni-Zou/DocBench
(each `{id}/` holds one `{id}.pdf` + `{id}_qa.jsonl`; 229 folders, 1,102 QA).

- [ ] Copy your local `data/docbench/data/` tree to the instance under
      `./data_volume/` so it mounts to `/app/data/docbench/data`:
```bash
mkdir -p data_volume
# from your local Windows machine (adjust key/host):
#   scp -i grammrag.pem -r /path/to/data/docbench/data/* ubuntu@<INSTANCE_IP>:~/gramm-rag-docbench/data_volume/
```
- [ ] Sanity-check the mount target has the folders:
      `ls data_volume | head` → should list `0  1  10  100 ...`
      `ls data_volume/0` → `0_qa.jsonl  P19-1598.pdf`

## 3. API keys

```bash
cp .env.example .env
# edit .env — set BOTH:
#   TOGETHER_API_KEY=...   (Qwen2.5-VL-72B generation)
#   OPENAI_API_KEY=...     (GPT-4 DocBench judge + optional KG triplets)
```
- [ ] Keys set (no placeholders). `.env` is gitignored — never commit it.

## 4. Build + launch the container

```bash
docker compose --env-file .env up -d --build
```
- [ ] Build succeeds (first build ~10–20 min: CUDA torch + PyG + magic-pdf).
- [ ] Container healthy: `docker compose ps`.
- [ ] Jupyter Lab reachable: open an SSH tunnel from your laptop
      `ssh -i grammrag.pem -L 8888:localhost:8888 ubuntu@<INSTANCE_IP>`
      then browse `http://localhost:8888` (no token). Open `docbench_e2e.ipynb`.

## 5. Configure the run (Phase 0, cell 1)

- [ ] **Pilot first:** leave `N_PILOT = 100` (fast smoke of the full pipeline).
- [ ] `RUN_JUDGE = True` (official GPT-4 accuracy) — set `False` to skip the paid
      judge and report ANLS/F1 only.
- [ ] `USE_PAGE_IMAGES = True` (Qwen-VL sees rendered answer pages) — set `False`
      for text-only prompts if you want to isolate the vision contribution.
- [ ] Proven levers are ON by default and should stay ON for the headline run:
      `USE_CROSS_ENCODER, HYBRID_FUSION, GRAPH_PAGE_GUIDE, ROUTE_ALL_HYBRID,
      SELF_HEAL_GENERATION`.

## 6. Execute

**Interactive (recommended for the pilot):** Kernel → Restart & Run All.

**Headless (recommended for the full run — survives disconnects):**
```bash
docker compose exec gramm-rag-docbench \
  python -m nbconvert --to notebook --execute --allow-errors \
    --ExecutePreprocessor.timeout=-1 \
    --output docbench_e2e_executed.ipynb docbench_e2e.ipynb
```

### Expected phase behaviour / gotchas
- [ ] **Phase 1** prints `Total QA records : 1,102`, `Unique pilot docs`.
- [ ] **Phase 3 (MinerU)** is the slow part — DocBench PDFs are large
      (financial/legal reports). Budget ~1–3 min/doc; the ~80–90 pilot docs may
      take **1–3 h** on first run. It is **cached** (`parsed/*.json`), so
      re-runs skip it. First doc also downloads MinerU model weights.
- [ ] **Phase 4** downloads E5-Mistral-7B + SigLIP on first run (a few GB), then
      caches `*_text.pt / *_text_raw.pt / *_img.pt`. Confirm `_text_raw.pt` is
      written (semantic vector retrieval depends on it).
- [ ] **Phase 8** prints `FAISS indices built (in-memory, from _text_raw.pt)`.
- [ ] **Phase 9** logs per-question `route=... R=... refused=...`.
- [ ] **Phase 10** prints the headline table (Judge Acc / ANLS / F1 / EM /
      QuoteRec), the per-type judge table, paired bootstrap CI, and the funnel.

## 7. Collect results

Everything lands in `results/` (mounted at `./cache/results` on the host):
- [ ] `summary_docbench.json` — headline metrics + judge accuracy + config
- [ ] `analysis_docbench.json` — paired bootstrap + win/loss + funnel
- [ ] `analysis_extended_docbench.json` — forest CIs / correlation / difficulty
- [ ] `gramm_docbench_s42.json`, `baseline_vector_docbench.json` — raw per-Q data
- [ ] `results/figures/*.png` — quote-recall, bootstrap, funnel, forest, corr,
      scatter, reward-vs-ANLS
- [ ] Copy back to your machine:
      `scp -i grammrag.pem -r ubuntu@<INSTANCE_IP>:~/gramm-rag-docbench/cache/results ./docbench_results`

## 8. Full run

Once the pilot looks right:
- [ ] Set `N_PILOT = None` in Phase 0 (full 1,102-question run; trains the
      DeBERTa router instead of the pilot's 1-epoch pass).
- [ ] **Clear stale results** so the config-aware cache recomputes cleanly:
```bash
docker compose exec gramm-rag-docbench bash -lc 'rm -f results/*.json && \
  rm -rf results/models/hgt_docbench results/models/router_docbench \
         results/models/reward_docbench.json'
```
  (Result JSONs are also auto-invalidated when `RUN_CONFIG` changes, but a full
  vs pilot change is worth clearing explicitly.)
- [ ] Re-run headless (Step 6). Budget: MinerU parse of all 229 docs is the long
      pole (can be several hours first time); generation+judge ~$8–15 API.

## 9. Shut down

- [ ] `docker compose down`
- [ ] **Shelve or delete** the JetStream2 instance to stop burning allocation
      (`openstack server shelve <id>` or via the Exosphere/Horizon UI).

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `[GENERATION_ERROR]` on every question | wrong/absent `TOGETHER_API_KEY`, or model name | Confirm `Qwen/Qwen2.5-VL-72B-Instruct` is serverless-available on your Together account; check `.env` loaded (Phase 0 prints "API keys loaded from .env") |
| Judge accuracy all 0 | `RUN_JUDGE=False` or no `OPENAI_API_KEY` | Set both; Phase 10 prints "GPT-4 judge ready" when active |
| Phase 3 stalls / OOM on a giant PDF | very long report | it's cached per-doc; let it finish, or temporarily lower the pilot size |
| Results look identical after a config change | stale cache | `RUN_CONFIG` should auto-recompute; if unsure, delete `results/*.json` |
| `magic-pdf` import error | MinerU weights not fetched | first parse downloads them; ensure network egress is open |
| No page images in prompts | PyMuPDF missing or `USE_PAGE_IMAGES=False` | it's in requirements; Phase 8 prints "Page-image rendering: ON/OFF" |
| Notebook shows old code after `gen_notebook.py` | Jupyter cached the old tab | close & reopen `docbench_e2e.ipynb` AND restart the kernel |
