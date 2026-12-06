# Architecture overview

CDS **ADHD** (Mamba RAG): a codebase assistant that answers questions about Cornell Data Science repos with citations. The research angle is whether a small **Mamba-3** model can do that under tight compute versus a similarly sized Transformer (Transformer baseline not started).

Snapshot: **2026-12-06**, branch `boss_ranker`. Details and numbers live in `STATUS.md`, `mamba3/FINETUNE.md`, and `mamba3/RESULTS.md`.

---

## End-to-end pipeline

```text
CDS GitHub org
      │
      ▼
 ingest/          crawl → filter → secret scan → chunk
      │
      ▼
 chunks.jsonl  ──►  index/  ──►  Postgres + pgvector
                      │              (1024-d embeddings)
                      ▼
                 retrieval/     BM25 + cosine → RRF → Qwen rerank
                      │
                      ▼
              prompting / RAG prompt   ([1], [2], … + question)
                      │
                      ▼
              inference/  Mamba-3 /generate   →  answer + citations
                      │
                      ▼
                    app/   static chat demo
```

Contracts (schemas the pieces must speak):

| Contract | Role |
|---|---|
| `contracts/chunk.schema.json` | One indexed chunk |
| `contracts/retrieve.schema.json` | Ranked chunks for a question |
| `contracts/generate.schema.json` | Generation request/response (RAG path) |

---

## Component map

| Package | Job | Status |
|---|---|---|
| `mamba3/` | Load + generate; CPT/SFT training stack | Usable; CPT shipped, SFT weak |
| `ingest/` | Org crawl, filter, gitleaks, tree-sitter chunking | Done on main |
| `index/` | Schema, load chunks, embed with Qwen | Code exists; corpus embed in progress / local |
| `retrieval/` | `retrieve()` BM25 → hybrid → rerank | Implemented on `boss_ranker` |
| `inference/` | FastAPI `/generate` (RAG) + `/generate_demo` (raw) | Partial; demo wired to Andy UI |
| `prompting_eval/` | RAG prompt builder + SFT textbook JSONL | Prompt + data; no full eval harness |
| `app/` | Static CDS-style chat UI | Demo only; calls `/generate_demo` |
| `contracts/` | Shared JSON schemas | Done |

**Frozen (not trained by us):**

- Embedder: `Qwen/Qwen3-Embedding-0.6B` (1024-d)
- Reranker: `Qwen/Qwen3-Reranker-0.6B`
- Tokenizer: `unsloth/Llama-3.1-8B` (same as Mamba-3 checkpoints)

---

## Models we train (generator only)

We only train the **Mamba-3 SISO language model**. Embedder and reranker stay off-the-shelf.

### Family

| Id | Role |
|---|---|
| `state-spaces/mamba3-siso-443m` | Working size (`d_model=1024`, 24 layers, no attention) |
| `siso-187m` | Earlier smoke / laptop size |
| Larger SISO / MIMO | Out of scope until 443M recipe is solid |

**Backends:** `official` (`mamba_ssm` on CUDA) for training; `torch` port for generation (official `generate` still broken on the pod). Context length **2048**. Full weights, **no LoRA** for CPT.

### Training stages

```text
V0  Hub base (FineWeb-Edu web text)
      │
      ▼ CPT — continued pretraining on code
V1  cpt/last     ← ship this for generation base
      │
      ▼ SFT — supervised citation / explanation
V2–V4  sft/*     ← format yes, explanations no (do not ship)
```

#### CPT (continued pretraining)

| | |
|---|---|
| **Goal** | Teach code next-token modeling (base never saw code) |
| **Data** | `codeparrot/codeparrot-clean` (not CDS repos) |
| **Packed** | ~75.0M train tokens; skipped shards 021, 029, 045, 053 |
| **Budget** | 60M tokens used; batch 2 × accumulate 4; seq 2048 |
| **Optim** | AdamW, lr 2e-5 → 2e-6 cosine, ~3,663 steps, bf16 |
| **Hardware** | Runpod RTX 4090 Secure Cloud |
| **Artifact** | `checkpoints/cpt-last.tar.gz` → `/workspace/ckpts/cpt/last` |

#### SFT (supervised fine-tuning)

| | |
|---|---|
| **Goal** | Answer from numbered sources, cite `[1]`, abstain when empty |
| **Start from** | CPT checkpoint (V1), not Hub base |
| **Data** | CDS-derived textbook rows (question + **one** chunk + answer) |
| **Files** | `prompting_eval/sft_textbook_*.jsonl`, scaled to **304** train / **30** eval |
| **Shape** | ~71-word answers; ~11% fixed abstentions; no multi-chunk / distractors |
| **Runs** | 48 templated → 124 textbook → 304 scaled; various epoch counts |
| **Artifact** | `checkpoints/sft-scaled.tar.gz` (not recommended to ship) |

Why SFT failed at this scale: CPT moved the model toward **pure code**; a few hundred English explanation examples could not teach reliable Q&A. Larger or longer SFT hurt code perplexity without fixing loops.

---

## Evaluation — what we have vs what we don’t

### Have (recorded)

| Eval | Applies to | Metric / method | Result |
|---|---|---|---|
| Code perplexity (laptop baseline) | Hub `siso-187m` / `443m` | Python PPL | ~102 / ~77 |
| Code perplexity (cluster holdout) | Base → CPT → SFT | Same 614k CodeParrot tokens | Base **52.08** → CPT **27.25** → SFT ~28–37 |
| CPT reproducibility | V1 vs V1b | Same recipe, second pod | PPL **27.25** again |
| Qualitative CDS reads | SFT versions | Hand-read held-out answers | Cite format sometimes; loops / weak explanations |
| Unit / integration tests | Train stack, retrieval, contracts | `pytest` | Pack→CPT→reload; BM25/hybrid/rerank with fakes |

`mamba3/train/ppl.py` is the PPL CLI used on the cluster.

### Do **not** have yet

| Eval | Status |
|---|---|
| **50-question product eval** (STATUS step 10) | Not started |
| Automatic citation validity / abstention accuracy / repetition rate | Not started |
| Held-out **answer-token loss** on the 30 SFT eval rows | Not measured |
| Side-by-side **base vs CPT vs SFT** on the same 30 CDS questions | Not run formally |
| Retrieval recall / nDCG on a labeled qrel set | Not started |
| Transformer baseline, same data | Not started |
| End-to-end RAG latency / quality on full corpus | Embed/load were in progress; not a scored eval |

SFT “eval” file (`sft_textbook_eval.jsonl`, 30 rows) exists for future scoring; it was held out of training but **never used as a numeric benchmark**.

---

## Inference & serving

| Surface | What it does |
|---|---|
| `mamba3.generate` CLI | Raw completion |
| `POST /generate` | RAG contract: question + ranked `results` → cited answer |
| `POST /generate_demo` | Andy chat: `{prompt}` → `{answer}` (no retrieval) |
| `inference/compare_server.py` | Throwaway UI: base / CPT / SFT side-by-side (Runpod) |
| `inference/decode_harness.py` | Sampling + repetition penalty + loop cut + retries |
| `app/` | Static UI → `http://127.0.0.1:8000/generate_demo` |

Default demo model: **`siso-443m`** (`MODEL_NAME` env overrides; point at `checkpoints/cpt/.../last` for CPT).

Generation on laptop/pod for serving uses the **torch** backend. Decode harness fights collapse; it does **not** add facts — RAG does.

---

## Retrieval design (locked)

1. **v0** — in-process BM25 (`k1=1.2`, `b=0.75`) + code tokenizer  
2. **v1** — BM25 ∪ exact cosine (top 50 each) → reciprocal rank fusion (`1/(60+rank)`)  
3. **v2** — rescore top 20 with Qwen reranker; `score` = P(yes)

`retrieve(question, k=4, repos=None)` returns `contracts/retrieve.schema.json`. No public `/retrieve` HTTP route yet.

Corpus scale (org crawl): ~119 repos cloned, ~117 chunked → **~219k chunks**. Sample path uses `samples/chunks.jsonl` (100 rows).

---

## Data flow for a grounded answer (target)

1. User question (app or API)  
2. `retrieve()` against Postgres  
3. `build_rag_prompt` / `prompting_eval.prompt` — sources `[1]…[k]` + instructions  
4. Mamba-3 generate (prefer **CPT** weights)  
5. Return answer + source metadata; later: citation check  

Today the chat demo skips 2–3 and only does raw completion.

---

## What “done” looks like next

1. Full corpus embedded in Postgres (Supabase or local)  
2. App `/ask` (or prototype) calls `retrieve()` → `/generate` (RAG), not `/generate_demo`  
3. Larger / better SFT from CPT, or accept CPT + strong RAG prompt only  
4. **50-question eval** with citation / abstention / repetition metrics  
5. Optional Transformer twin for the research comparison  

---

## Quick file pointers

| Topic | Where |
|---|---|
| Pipeline status & step % | `STATUS.md` |
| CPT/SFT plan | `mamba3/FINETUNE.md` |
| CPT/SFT results & failure analysis | `mamba3/RESULTS.md` |
| Retrieval decision | `retrieval/README.md` |
| SFT data notes | `prompting_eval/sft_textbook_README.md` |
| App demo run | `app/README.md` |
