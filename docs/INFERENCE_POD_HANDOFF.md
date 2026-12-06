# Inference pod handoff (for RAG + Andy UI)

Snapshot: **2026-12-06**. Use this to restart / mirror hosting and wire Andy’s CDS chat prototype to CPT + RAG.

---

## Current pod status

| Pod | Id | Role | Status | Notes |
|---|---|---|---|---|
| **`mamba3-443-cpt-infer`** | `xljwdw87gc6v67` | **Inference (RAG + dual generators)** | Prefer this when `tt61…` host is full | A40 Secure, EU-SE-1, **$0.59/hr**. CPT on volume; Andy UI points here. Proxy: `https://xljwdw87gc6v67-8000.proxy.runpod.net` |
| `mamba3-443-cpt-infer-rag` | `tt61jtc8v2dksq` | Inference (RAG) | **EXITED** (host often full on resume) | A40 Secure, CA-MTL-1. Keep disk; start when host frees. Proxy: `https://tt61jtc8v2dksq-8000.proxy.runpod.net` |
| Embed pods (`adhd-embed-*`, `adhd-supabase-embed`) | various | Embedding only | EXITED | Do **not** repurpose for generation |
| Old train 4090s | `tza94i8gfu1xy2`, etc. | Training leftovers | EXITED | Host-full risk; not for serving |

**Reuse the infer pod** — `pod-action start` on `xljwdw87gc6v67` — rather than creating a new one if the volume still has checkpoints.

- Image: `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`
- Ports at create: `8000/http`, `22/tcp`, `startSsh: true`
- Env: `HF_HOME=/workspace/hf`, `MODEL_NAME=/workspace/ckpts/cpt/last`
- Proxy form when running: `https://tt61jtc8v2dksq-8000.proxy.runpod.net` (public, no auth)
- SSH (when up): proxy `ssh tt61jtc8v2dksq-6441281c@ssh.runpod.io` or direct from `get-pod` → `ssh.direct`

---

## What is already on the infer volume (`/workspace`)

These survived stop (persistent mount). Confirm after start:

| Path | Contents |
|---|---|
| `/workspace/ckpts/cpt/last/` | **Ship CPT** (`config.json` + `pytorch_model.bin`) |
| `/workspace/ckpts/sft/last/` | SFT scaled (format-only; do not prefer for product) |
| `/workspace/repo/` | Code snapshot: `mamba3/`, `inference/` (`compare_server`, `decode_harness`, `raw_server`) |
| `/workspace/venv/` | Python venv with `transformers`, `einops`, `fastapi`, `uvicorn` (+ system torch 2.8 cu128) |
| `/workspace/start_infer.sh` | Last pointed at **`inference.compare_server:app`** (multi-model UI) |
| `/workspace/hf/` | HF cache (base `siso-443m` was downloaded once for compare UI) |
| `/workspace/cpt-last.tar.gz`, `sft-scaled.tar.gz` | Archives still on disk |

Local mirrors (laptop): `checkpoints/cpt-last.tar.gz`, `checkpoints/sft-scaled.tar.gz`.

**Generation backend:** torch port (`MODEL_BACKEND=torch`), bf16 on CUDA. Official `mamba_ssm` generate was broken; training used official, serve with torch.

---

## Servers available in-repo (pick one for product)

| Entry | Use |
|---|---|
| **`inference.prototype_server:app`** | **Preferred for Andy UI** — `/ask` (RAG), `/generate` (RAG contract), `/generate_demo` (raw), CORS for `:3000` |
| `inference.compare_server:app` | Throwaway base/CPT/SFT compare UI (what last ran on the pod) |
| `inference.raw_server:app` | Raw CPT + decode harness only |

Andy's frontend (`app/app.js`) already calls:

```http
POST http://127.0.0.1:8000/ask
{"question": "...", "k": 5, "max_new_tokens": 96}
```

Expects `{ answer, sources, ... }`. Citations rendered in the UI.

RAG path code: `inference/ask.py` → `retrieve()` with **repo filter** → `rag_prompt` → generate.  
**Never** call `retrieve()` with `repos=None` on the full ~220k table (timeout). Default demo repos are in `DEMO_REPOS` / override with `ASK_REPOS`.

---

## Restart recipe (mirror / bring back inference)

1. Start pod `xljwdw87gc6v67` (or recreate same shape if volume lost: A40 Secure, 50GB persistent `/workspace`, ports `8000/http`+`22/tcp`, `minCudaVersion: "12.8"`). Quote **$0.59/hr**.
2. Sync **latest** repo (prototype_server + ask.py + retrieval) onto `/workspace/repo` — pod copy may be older than laptop `boss_ranker`.
3. Ensure `DATABASE_URL` on the pod points at the Postgres that has embeddings (Supabase / whatever the embed agent finished).
4. Start product server (not compare UI):

```bash
export HF_HOME=/workspace/hf
export MODEL_NAME=/workspace/ckpts/cpt/last
export MODEL_BACKEND=torch
export PYTHONPATH=/workspace/repo
export DATABASE_URL=...   # required for /ask retrieve
# optional: ASK_REPOS=CornellDataScience/adhd,...
setsid /workspace/venv/bin/uvicorn inference.prototype_server:app \
  --host 0.0.0.0 --port 8000 \
  </dev/null >/workspace/infer.log 2>&1 &
```

5. Health: `GET /health` — wait until model ready (loads in background; `/ask` can retrieve before generate is up). On CUDA, `LOAD_MODEL` defaults on; on CPU/MPS it defaults off so a laptop never loads weights.
6. Point Andy UI at the API:
   - UI (`app/app.js`) defaults to `https://xljwdw87gc6v67-8000.proxy.runpod.net` (override with `?api=` / `localStorage.adhd_api_base`).
   - Serve static UI only on the laptop: `python3 -m http.server 3000 --directory app` — **never** the model server.
   - CORS: set `CORS_ORIGINS` (default includes localhost + `*`). Proxy is public; do not leave open long-term without a secret.
7. Startup helper on the pod: `bash /workspace/repo/scripts/start_infer_rag.sh` (requires `DATABASE_URL`).

---

## Integrate RAG on Andy’s prototype (checklist)

1. **Serve CPT**, not Hub base / not SFT: `MODEL_NAME=/workspace/ckpts/cpt/last`.
2. Run **`prototype_server`** so `/ask` exists (UI already uses it).
3. **DB with embeddings** reachable from wherever `/ask` runs (laptop or pod). If generate is on Runpod and retrieve on laptop, either:
   - run full stack on pod with `DATABASE_URL`, or
   - keep retrieve+generate on one host (simplest).
4. Confirm `/ask` returns `generation_status: "generated"` and non-empty `sources`.
5. UI already shows citations; optional: surface `generation_status` / model id in the panel.
6. Stop the pod when idle (`stop`, not terminate) so CPT disk remains.

---

## What not to reuse

- Embed pods’ workspaces (no CPT serve layout).
- Compare-server as the product endpoint (wrong API for Andy).
- SFT checkpoint for demos (loops / weak explanations).
- Unfiltered `retrieve()` on full corpus.

---

## One-line target

**Pod `xljwdw87gc6v67` RUNNING → CPT + CodeGen + `prototype_server` + `DATABASE_URL` → Andy `app/` → `POST https://xljwdw87gc6v67-8000.proxy.runpod.net/ask` with `generator: mamba|codegen` (same RAG path).**
