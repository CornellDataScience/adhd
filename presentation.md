# ADHD — Detailed Presentation

**Cornell Data Science research project**  
**Full title:** *ADHD — Adaptive Document & Code Help with Mamba-3*  
**Audience:** advisors, teammates, demo reviewers  
**Snapshot:** 2026-12-06 · branch work around `boss_ranker` / RAG + CPT serving  

Use this document as a **long-form talk outline** (speaker notes + slide bullets).  
Shorter slide deck: `docs/progress-talk-10min.md` → `docs/ADHD-progress-10min.pdf`.  
Operational serving notes: `docs/INFERENCE_POD_HANDOFF.md`.

---

## 0. Talk agenda (~15–20 min detailed / ~10 min compressed)

| # | Section | Time |
|---|---|---|
| 1 | One-sentence pitch & research question | 1 min |
| 2 | Why Mamba / SSM vs Transformer | 2 min |
| 3 | Product goal (CDS RAG assistant) | 1 min |
| 4 | End-to-end architecture | 3 min |
| 5 | Repo map (what each package does) | 2 min |
| 6 | Ingest → index → retrieve (frozen models) | 2 min |
| 7 | Training: CPT win, SFT miss | 3 min |
| 8 | Results table & fair compare rules | 2 min |
| 9 | Inference, Andy demo, dual-generator | 2 min |
| 10 | Live demo | 2–3 min |
| 11 | Conclusions & next steps | 2 min |

---

## 1. One-sentence pitch

> We built a **cited RAG assistant** over Cornell Data Science GitHub repos, and asked whether a small **Mamba-3 (443M) state-space model**, after **code continued pretraining**, can serve as the generator under tight compute — versus a similarly sized public Transformer twin on the **same retrieve → prompt path**.

**What we proved numerically:** CPT cuts held-out code perplexity **52.08 → 27.25**.  
**What the demo shows today:** retrieval + citations are the reliable half; small generators still often collapse on open CDS Q&A.

---

## 2. Motivation & research question

### Why this project exists

- CDS has many public repos; people ask “where is X?” / “how does Y work?”
- Full-size LLMs work but are expensive to host and hard to keep grounded in *our* code
- Small models need **retrieval** (facts from the index) and **domain adaptation** (code next-token skill)

### Research question

> Under tight compute, how well can **Mamba-3 SISO 443M** power a cited codebase assistant compared with a **similarly sized Transformer**, when retrieval and prompting are held fixed?

### What is *not* the claim

- Not “Mamba beats GPT-4 on CDS chat”
- Not “we trained a matched Transformer CPT twin” (we use a **public** code LM as serving baseline)
- Not “SFT made explanations production-ready” (it did not)

---

## 3. Background — Transformers vs state-space models

### Transformers (attention)

- Every token can attend to every earlier token
- Quality is excellent; cost grows roughly **quadratically** with context length
- Dominant architecture for chat and code LLMs

### State-space models / Mamba

- Compress history into a **fixed-size state**; update as tokens arrive
- Cost closer to **linear** in sequence length
- Attractive when you want long context under a GPU budget

### Mamba-3 in this repo

| Item | Value |
|---|---|
| Working checkpoint family | `state-spaces/mamba3-siso-443m` |
| Config | `d_model=1024`, 24 layers, **no attention**, SISO (not MIMO) |
| Context | 2048 tokens |
| Tokenizer | `unsloth/Llama-3.1-8B` (tied embeddings) |
| Pretrain data (Hub) | FineWeb-Edu web text (~100B tokens) — **not code** |
| Also available | `siso-187m` (smoke/laptop), larger SISO/MIMO ids |

**Two backends, one API**

| Backend | When | Notes |
|---|---|---|
| `official` | Linux + CUDA + `mamba_ssm` | Training; Triton/SISO kernels |
| `torch` | CPU / MPS / CUDA | Pure PyTorch port in `mamba3/mamba3_torch.py`; **serving generate** |

Official `generate` still broken on the pod (einops shape). **Serve with torch.** Train with official.

---

## 4. Product goal

Build a **RAG assistant for CDS codebases**:

1. **Index** public CDS repos (crawl → filter → secret-scan → chunk → embed)
2. **Retrieve** the chunks that answer a question (hybrid + rerank)
3. **Generate** a short answer that **cites** `[1]…[k]` or **abstains**
4. Show sources in the UI (Andy’s CDS-style chat)

**Only the generator is trained by us.**  
Embedder + reranker stay off-the-shelf Qwen models.

---

## 5. End-to-end architecture

```text
CDS GitHub org
      │
      ▼
 ingest/          crawl → filter → gitleaks → tree-sitter chunks
      │
      ▼
 chunks.jsonl  ──►  index/  ──►  Postgres + pgvector (1024-d)
                      │
                      ▼
                 retrieval/     BM25 + cosine → RRF → Qwen rerank
                      │
                      ▼
              RAG prompt   ([1], [2], … + question + instructions)
                      │
                      ▼
              inference/  Mamba CPT (or CodeGen twin)  →  answer + citations
                      │
                      ▼
                    app/   static “Ask CDS” chat (Andy demo)
```

### Contracts (shared schemas)

| Schema | Role |
|---|---|
| `contracts/chunk.schema.json` | One indexed chunk |
| `contracts/retrieve.schema.json` | Ranked chunks for a question |
| `contracts/generate.schema.json` | RAG generate request/response |

### Ask path (product)

```text
POST /ask  { question, k, repos?, generator: mamba|codegen }
    → resolve_repos (never unfiltered on full table)
    → retrieve() + hygiene / score gate
    → build_rag_prompt
    → generate_text(selected generator)
    → { answer, generation_status, sources, timings }
```

Statuses you will see in demos: `generated` · `collapsed` · `no_results` · `model_not_ready` · `generation_error`.

---

## 6. Repository map

| Package | Job | Status (honest) |
|---|---|---|
| `mamba3/` | Load, generate, CPT/SFT train stack, PPL CLI | CPT shippable; SFT not |
| `ingest/` | Org crawl, filters, gitleaks, tree-sitter chunking | Done on main |
| `index/` | Postgres schema, load chunks, Qwen embed job | Code exists; corpus on remote DB |
| `retrieval/` | BM25 → hybrid RRF → Qwen rerank | Implemented; unit-tested with fakes |
| `inference/` | FastAPI `/ask`, `/generate`, `/generate_demo`, generators, decode harness | Live on Runpod |
| `prompting_eval/` | RAG prompt helpers + SFT textbook JSONL | Data + prompt; no full auto eval harness |
| `app/` | Static CDS chat → `/ask` with model picker | Demo UI |
| `contracts/` | JSON schemas | Done |
| `docs/` | Talks, handoff, RAG before/after notes | Living |
| `tests/` | Torch vs reference, train pack→CPT, retrieval fakes | CI via pytest |

**Frozen (not trained by us)**

- Embedder: `Qwen/Qwen3-Embedding-0.6B` → 1024-d L2-normalized  
- Reranker: `Qwen/Qwen3-Reranker-0.6B` → score = P(yes)  
- Tokenizer: Llama-3.1-8B (Mamba checkpoints)

---

## 7. Ingest (steps 3–4)

**Goal:** turn the CDS GitHub org into `chunks.jsonl` safe to index.

| Stage | Module | Behavior |
|---|---|---|
| Crawl | `ingest/crawler.py` | Shallow-clone public org repos → `manifest.json` |
| Filter | `ingest/filters.py` | Drop deps, media, secrets-ish paths, oversized files; notebooks → Python |
| Secrets | `ingest/secret_scan.py` | gitleaks → `[REDACTED:…]` |
| Chunk | `ingest/chunker.py` | tree-sitter defs + markdown headings; **~200–350** Llama-3.1 tokens |
| Pipeline | `ingest/pipeline.py` | `uv run python -m ingest.pipeline …` |

**Corpus scale (org crawl recorded in results)**

- ~119 / 140 public repos pass filters; 117 chunked  
- **~219k chunks**  
- Sample for local work: `samples/chunks.jsonl` (100 rows)

**Demo filter:** `/ask` never runs `retrieve(repos=None)` on the full table (timeouts). Default `DEMO_REPOS` is a small CDS set (`adhd`, `adaptive-cache`, `geometry-dash-rl`, `EuclidRL`, …).

---

## 8. Index & embeddings (step 5)

| Piece | Detail |
|---|---|
| Schema | `index/schema.sql` — metadata + `embedding vector(1024)` + `embedding_model` |
| Load | `index/load_chunks.py` — upsert text/metadata (not embeddings) |
| Embed | `index/embed.py` — Qwen3-Embedding-0.6B; query uses instruction wrapper; docs = raw chunk text |
| Serving DB | Remote Postgres (e.g. Supabase) via `DATABASE_URL` on the inference pod |

Exact cosine in-process until the table warrants an ANN index (no HNSW required for the demo set).

---

## 9. Retrieval (step 6) — locked design

```text
v0  BM25 (k1=1.2, b=0.75) + code tokenizer (camelCase / snake_case aware)
v1  BM25 ∪ exact cosine (top 50 each) → reciprocal rank fusion  1/(60+rank)
v2  Rescore top 20 with Qwen3-Reranker-0.6B; score = P(yes); return top k
```

Entry point: `retrieval.retrieve.retrieve(question, k=…, repos=…)`.  
Hygiene / min score / collapse gates live in `inference/ask.py` + `retrieve_hygiene.py` so junk prose is less likely to be shown as a confident answer.

**What retrieval is good at (live probes):** right repo and files for CDS questions (e.g. geometry-dash → imitation/ppo/dagger; EuclidRL → README/prover; FTM-Snake → `snake.rs`).

---

## 10. Prompting & generation contract

RAG prompt (`inference/rag_prompt.py`):

- Numbered sources `[1]…[k]` with repo/path/lines + text  
- Instruction to cite or say it does not know  
- Question last  

Decode harness (`inference/decode_harness.py`):

- Sampling (`top_k`, `top_p`, temperature), repetition penalty  
- Loop / n-gram cut, retries on collapse  

**Collapse gate (product honesty):** if the LM output looks collapsed/stuttery/off-topic, `/ask` returns **sources only** with `generation_status: collapsed` instead of hallucinated prose.

---

## 11a. One-slide nitty gritty (ops cheat sheet)

| Piece | Detail |
|---|---|
| **Model** | `mamba3-siso-443m` · `d_model=1024` · 24 layers · no attention · tokenizer `Llama-3.1-8B` (128k) |
| **CPT** | CodeParrot-clean · **60M** of **75M** packed tokens · batch 2×2048, accum 4 · lr 2e-5→2e-6 cosine · **3,663** steps · full weights, bf16, **no LoRA** · ~21.5k tok/s on **RTX 4090** |
| **CPT time / $** | ~**1.3–4.7 hr**/run · two pods · **~$5.37** total · PPL **52.08 → 27.25** (reproduced) |
| **SFT (not shipped)** | 48 → 124 → **304** cited Q&A rows · up to 40 epochs · format yes, comprehension no · demo = **CPT only** |
| **Corpus** | **119**/140 CDS repos crawled · **117** chunked · **~219k** chunks (~200–350 tok, tree-sitter + gitleaks) |
| **DB** | Remote **Postgres + pgvector** (Supabase) · `embedding vector(1024)` · load text then embed |
| **Embed / rerank** | Frozen **Qwen3-Embedding-0.6B** · **Qwen3-Reranker-0.6B** · not trained by us |
| **Retrieve** | BM25 ∪ cosine → **RRF** → rerank top 20 → **k=3** · always `repos=` filter |
| **Serve** | Runpod **A40** · `/ask` retrieve → prompt → generate · collapse gate → citations |

---

## 11. Training the generator (only trainable piece)

```text
V0  Hub base  siso-443m   (FineWeb-Edu)
      │
      ▼  CPT — continued pretraining on code
V1  cpt/last              ← SHIP THIS
      │
      ▼  SFT — citation / explanation
V2–V4  sft/*              ← format yes, comprehension no — DO NOT SHIP
```

### Why CPT (continued pretraining)

Base never saw code. CPT = next-token on raw code so the model can *model* code at all.

| CPT detail | Value |
|---|---|
| Data | `codeparrot/codeparrot-clean` (~75M packed train tokens; 60M budget used) |
| Not CDS repos | Avoid memorizing the eval surface; CDS facts stay in retrieve() |
| Optim | AdamW, lr 2e-5 → 2e-6 cosine, batch 2 × accum 4, seq 2048, bf16 |
| Steps | ~3,663 |
| Hardware | Runpod RTX 4090 Secure Cloud |
| Full weights | **No LoRA** — SSM params (`dt_bias`, `B`/`C`, …) must move for domain shift |
| Artifact | `checkpoints/cpt-last.tar.gz` → `/workspace/ckpts/cpt/last` |

### Why SFT failed (at this scale)

| Attempt | Data | Observation |
|---|---|---|
| V2 | 48 templated | Learns `[1]`; loops |
| V3 | 124 textbook | Still loops / shallow |
| V3b | 124 × 40 epochs | Code PPL **37.2**, web drift — worse |
| V4 | 304 scaled | Still loops; PPL ~28.7 |

**Finding:** 48 → 304 examples did not fix comprehension. More epochs hurt code PPL. CPT pulled the model toward pure code; a few hundred English explanation rows cannot teach reliable Q&A.

SFT data lives under `prompting_eval/sft_textbook_*.jsonl` (304 train / 30 eval held out; eval **never** scored numerically).

### Train CLIs (`mamba3/train/`)

| Command | Role |
|---|---|
| `pack` | Tokenize + pack length 2048 |
| `smoke` | Wiring / tiny GPU check |
| `cpt` | Continued pretraining |
| `sft` | Supervised citation pass |
| `ppl` | Held-out perplexity |

---

## 12. Results (what to put on the results slide)

### The number that matters

| Checkpoint | Held-out CodeParrot PPL (614k tokens) |
|---|---|
| V0 base | **52.08** |
| V1 CPT | **27.25** (−47.7%) |
| V1b CPT (2nd pod, same recipe) | **27.25** (reproduced) |
| SFT variants | ~28–37 (worse or flat vs CPT; not better Q&A) |

Laptop baselines (different eval): ~102 (187M) / ~77 (443M) Python PPL on MPS — weak because Hub weights are web-only.

### Fair compare vs public Transformer

| | Mamba base | Mamba CPT | Mamba SFT | CodeGen-350M-mono |
|---|---|---|---|---|
| Size | 443M SSM | 443M SSM | 443M SSM | **350M Transformer** |
| Code prior | web | +60M CPT | + small SFT | **71.7B Python** (public) |
| Our code PPL | 52.08 | **27.25** | ~28–29 | *different tok/eval — don’t mix* |
| Ship? | no | **yes** | no | public **RAG twin** only |

**Closest public Transformer twin for demos:** `Salesforce/codegen-350M-mono`  
(Size twin alt: `EleutherAI/pythia-410m` — general, not code.)

**Rule:** same `/ask` RAG path + same CDS questions = fair **serving** comparison.  
**Not** a matched train recipe; do not mix PPL across tokenizers/evals.

### Live dual-generator probes (2026-12-06)

- Retrieval: consistently correct repos/files  
- Both Mamba CPT and CodeGen: frequent `collapsed` or weak prose on natural CDS questions  
- Demo value today: **citations + retrieve quality**; LM text is optional polish  

---

## 13. Inference & Andy demo

### Servers

| Entry | Use |
|---|---|
| `inference.prototype_server:app` | **Product** — `/ask`, `/generate`, `/generate_demo`, `/health` |
| `inference.generators` | Pluggable `mamba` + `codegen` loaders |
| `inference.compare_server` | Throwaway base/CPT/SFT UI |
| `inference.raw_server` | Raw CPT + harness only |

### Env (pod)

```bash
MODEL_NAME=/workspace/ckpts/cpt/last
MODEL_BACKEND=torch
LOAD_MODEL=1
LOAD_GENERATORS=mamba,codegen
DATABASE_URL=…          # required for /ask
CORS_ORIGINS=…          # includes localhost:3000
```

Helper: `scripts/start_infer_rag.sh`

### Andy UI (`app/`)

```bash
python3 -m http.server 3000 --directory app
```

- Overlay chat on CDS projects iframe  
- Posts to Runpod proxy `/ask`  
- **Model picker:** Mamba CPT vs CodeGen-350M (same RAG)  
- Override API: `?api=` or `localStorage.adhd_api_base`  

**Do not load Mamba/Qwen on a laptop for demos.** Inference stays on the GPU pod.

### Current pod note (handoff)

Preferred when hosts free: A40 Secure ~**$0.59/hr**.  
Volume holds CPT, venv, repo sync. Stop (don’t terminate) when idle so disk remains.

---

## 14. What we measured vs what we did not

### Have

- Code PPL base → CPT → SFT (same holdout)  
- CPT reproducibility on a second pod  
- Qualitative CDS reads of SFT outputs  
- Unit/integration tests (train pack→CPT, retrieval with fakes, contracts)  
- Live `/ask` dual-generator smoke on demo repos  

### Do not have yet (say this out loud)

- Formal **50-question** product eval (STATUS step 10)  
- Automatic citation validity / abstention accuracy / repetition rates  
- Held-out **answer-token loss** on the 30 SFT eval rows  
- Labeled retrieval nDCG / recall  
- **Matched** Transformer CPT twin (same data/recipe)  
- Scored end-to-end RAG quality on full ~220k corpus  

---

## 15. Cost & engineering footnotes (optional slide)

- CPT+SFT cluster spend recorded ~**$5–6** order of magnitude for early runs (see `mamba3/RESULTS.md`)  
- Serving A40 ~$0.59/hr while demoing  
- Stopped pods whose **host is full** cannot restart — keep a second volume/pod strategy  
- Official generate broken → torch serve  
- Never `retrieve()` without a repo filter on the full table  

---

## 16. Demo script (suggested questions)

Ask each question **twice** (Mamba CPT, then CodeGen) so the audience sees same sources:

1. *How does geometry-dash-rl train its agent?*  
2. *What does EuclidRL implement?*  
3. *What is FTM-Snake?*  
4. *How does load_model pick a backend?* (adhd repo)  
5. Off-topic control: *Who is the President of France?* → expect `no_results` / abstain  

**Narrate:** “Watch the citations; if the model collapses we show sources instead of fake confidence.”

---

## 17. Conclusions (use this wording)

1. **CPT worked.** Domain-adapting Mamba-3 443M on code is a real, reproducible win (**52 → 27** PPL). That is the core model result.  
2. **SFT did not ship.** Format (`[1]`) without comprehension; more data/epochs in the hundreds did not fix it and can hurt code PPL.  
3. **RAG is the product backbone.** Hybrid retrieve + rerank finds the right CDS chunks; citations make the assistant usable even when LM text is weak.  
4. **Fair serving compare ≠ architecture victory.** Same `/ask` path vs public CodeGen shows the bottleneck is still **answering**, not finding — do not claim Mamba beat Transformer on chat quality from this demo.  
5. **Ship stance:** **CPT weights + RAG + collapse/abstain gates.** Treat generation polish (better SFT, larger model, stronger prompts) as next research, not as today’s proof.

**One-line close**

> *CPT improves next-token modeling on code; the assistant is retrieve-grounded; swapping generators shows the remaining gap is reliable Q&A, not indexing.*

---

## 18. Next steps (roadmap slide)

| Priority | Work |
|---|---|
| P0 | Keep demo pod recipe documented; stop when idle |
| P1 | 50-question eval with citation / abstention / collapse metrics |
| P1 | Better SFT from CPT (multi-chunk, distractors, human-reviewed) *or* accept CPT + strong RAG only |
| P2 | Matched Transformer CPT twin (same CodeParrot recipe) for the headline research compare |
| P2 | Retrieval qrels / nDCG on a labeled set |
| P3 | Larger Mamba only after 443M Q&A recipe is solid |

---

## 19. Appendix — key file pointers

| Topic | Path |
|---|---|
| Architecture overview | `ARCHITECTURE.md` |
| Pipeline status / step % | `STATUS.md` |
| CPT/SFT plan | `mamba3/FINETUNE.md` |
| CPT/SFT results | `mamba3/RESULTS.md` |
| Retrieval decision | `retrieval/README.md` |
| Inference serve | `inference/README.md`, `docs/INFERENCE_POD_HANDOFF.md` |
| RAG hygiene before/after | `docs/rag-before-after.md` |
| 10-min Marp slides | `docs/progress-talk-10min.md` |
| Andy UI | `app/README.md`, `app/app.js` |
| Start script | `scripts/start_infer_rag.sh` |

---

## 20. Slide title checklist (copy into a deck)

1. Title — ADHD: Mamba-3 RAG for CDS  
2. Research question  
3. SSM vs Transformer  
4. Goal — cited CDS assistant  
5. System diagram (ingest → retrieve → generate)  
6. Repo / component map  
7. Retrieval stack (BM25 → RRF → rerank)  
8. Training diagram (base → CPT → SFT)  
9. Results — PPL 52 → 27  
10. SFT honest miss  
11. Fair compare vs CodeGen (same RAG)  
12. Demo  
13. Conclusions  
14. Next steps  

---

*End of presentation source. Update numbers from `mamba3/RESULTS.md` and serving IDs from `docs/INFERENCE_POD_HANDOFF.md` before each talk.*
