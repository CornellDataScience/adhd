# Mamba-3 443M fine-tuning: results, versions, and the comprehension problem

Period: 2026-12-03 to 2026-12-04. Model: `state-spaces/mamba3-siso-443m` (Mamba-3 SISO, `d_model=1024`, `n_layer=24`, no attention layers). Goal: a CDS RAG assistant that **explains** Cornell Data Science code from retrieved chunks, citing them, and abstains when the chunks do not contain the answer. It does not generate code.

This file records what was run, what was measured, and what was only observed by reading outputs. Where a number was not recorded, the table says so.

## 1. Summary

| Question | Answer |
|---|---|
| Does continued pretraining (CPT) on code work? | **Yes.** Held-out code perplexity 52.08 → 27.25 (-47.7%). Reproduced on a second pod with the same recipe. |
| Does the citation SFT work? | **Format yes, comprehension no.** The model learns to end with `[1]`. On held-out CDS questions its answers still loop and drift. |
| Does more SFT data fix it? | **Not at this scale.** 48 → 124 → 304 examples did not change the failure. |
| Does more SFT training fix it? | **No, it hurts.** 40 epochs raised code perplexity to 37.2 with generic web drift. |
| Shippable artifact today | The **CPT checkpoint** (`checkpoints/cpt-last.tar.gz`). No SFT checkpoint is shippable. |
| Spend | About $5.37 across two runs (balance $17.92 → $12.54 on Dec 4). Both runs together exceeded the 2–3 hour goal. |

## 2. Setup

| Item | Value |
|---|---|
| Hardware | RTX 4090, Runpod Secure Cloud, $0.89/hr |
| Throughput | About 21.5k tokens/s at batch 2 × sequence 2048. Batch 4 runs out of memory. Needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. |
| Backend | Official `mamba_ssm` 2.3.2.post1 (SISO Triton path) for training. Torch port for generation. |
| Tokenizer | `unsloth/Llama-3.1-8B` (vocab 128256), unchanged |
| Training | Full weights, no LoRA, bf16 autocast, AdamW |
| CPT corpus | `codeparrot/codeparrot-clean`, 75,001,856 training tokens (36,622 blocks), skipping flagged shards 021, 029, 045, 053 |
| CPT holdout | 3,000,320 tokens (1,465 blocks) from other shards |
| Perplexity set | 614,100 held-out CodeParrot tokens |
| CPT recipe | 60M-token budget, batch 2 × accumulate 4, lr 2e-5 → 2e-6 cosine, 3,663 optimizer steps |
| Org crawl | 119 of 140 public repos pass the crawler filters. All 119 cloned. 117 chunked into 219,682 chunks (`F1ML2` and `de-inference-image-frontend` failed chunking). |
| Secret handling | Existing `ingest/secret_scan.py` (gitleaks) with `[REDACTED:<rule>]` markers. `gitleaks detect` on the textbook files: no leaks. |

Why CodeParrot and not StarCoder: StarCoderData is gated and had flagged shards. CodeParrot needed no token.

## 3. Versions and results

All perplexity numbers below are on the **same held-out CodeParrot code set** (614,100 tokens). They measure whether the model still models code. **They do not measure explanation quality.** No metric on the CDS eval questions was recorded in either run (see section 5).

| Version | What it is | Data | Training | Code PPL (loss) | Held-out CDS answers (observed) |
|---|---|---|---|---|---|
| **V0** base | `mamba3-siso-443m` untouched | n/a | n/a | **52.08** (3.953) | not run |
| **V1** CPT | Code continued pretraining | 75.0M tokens, 60M used | 3,663 steps, lr 2e-5 → 2e-6 | **27.25** (3.305) | not run |
| **V1b** CPT repeat | Same recipe on a new pod (EU-RO-1) | same | same | **27.25** | not run |
| **V2a** SFT, 48 templated | Citation SFT from V1, templated from docstring extracts | 48 rows | 3 epochs, lr 2e-6 | not recorded | Learned `[1]`. Answers loop and repeat. |
| **V2b** SFT, 48 templated, long | Same data, harder | 48 rows | 30 epochs, lr 1e-5, 1,440 steps | **29.39** (3.381) | Learned `[1]`. Sampled text incoherent and repetitive. |
| **V3** SFT, textbook 124 | Hand-reviewed explanation rows | 124 train rows | 10 epochs, lr 1e-5, 1,240 steps | **27.9** | `[1]` appears. Held-out answers still loop. |
| **V3b** SFT, textbook 124, long | Same data, 4× epochs | 124 train rows | 40 epochs, lr 1e-5 | **37.2** | Generic web drift. Worse than V3. |
| **V4** SFT, textbook 304 | Textbook plus 180 new rows | 304 train rows, 80 repos | 12 epochs, lr 1e-5, 3,648 steps | **28.74** | `[1]` appears. Still loops, and sometimes stops before `[1]`. |

Reading the table:

- **CPT is the only version with a clear gain.** 52.08 → 27.25, and it reproduced exactly on a second pod, so it is stable and not luck.
- **Every SFT version costs code perplexity** relative to V1 (27.25 → 27.9 / 28.74 / 29.39 / 37.2). The small increases for V3 and V4 are not alarming. V3b shows what over-training does.
- **Perplexity cannot rank the SFT versions.** V3 has the best code PPL of the SFT runs, but that says nothing about whether its explanations are better. The held-out answers looked equally bad across V2b, V3, and V4.
- **More examples did not help.** 48 → 124 → 304 left the qualitative failure unchanged. This is the key finding. The bottleneck is not the count of examples in this range.

## 4. The datasets

| File | Rows | Notes |
|---|---|---|
| `prompting_eval/sft_textbook_train.jsonl` | 124 | First textbook. Written by three parallel subagents from sampled `data/chunks.jsonl` chunks. |
| `prompting_eval/sft_scale_{a,b,c}.jsonl` | 60 + 60 + 60 | Three more shards. |
| `prompting_eval/sft_textbook_train_scaled.jsonl` | 304 | 124 + 180. 80 repos. 0 overlap with the eval file. |
| `prompting_eval/sft_textbook_eval.jsonl` | 30 | Held out. Never trained on. |

Properties of the 304-row set (measured):

- Answer length: mean 71 words, min 10, max 110. Non-abstentions are 3–5 grounded sentences ending in `[1]`.
- Prompt length: mean about 144 words, max 327. Short.
- **Every row has exactly one source chunk** (`len(results) == 1` for all 304 rows). No row has two or more chunks, and no row has a distractor next to the right chunk.
- 33 of 304 rows (about 11%) are abstentions with the fixed string `I don't know. The sources do not contain the answer.`

Why the old 48-row set was retired: it was generated from docstring extracts and taught the output format, not the content.

## 5. What we did not measure

This is the main gap in the work so far.

1. **No held-out answer loss.** SFT was never evaluated by next-token loss on the 30 eval rows' answer tokens. We only read samples by hand. We cannot say whether V3 beat V4 on the thing that matters.
2. **No automatic generation metrics.** No citation-validity rate, abstention accuracy, repetition rate, or overlap with reference answers. "Still loops" is a human reading of a handful of samples.
3. **No baseline answers.** The base model (V0) and the CPT model (V1) were never run on the same 30 questions with the same prompt, so we cannot say how much SFT improved or hurt answers.
4. **No Transformer comparison.** The project's headline experiment (Mamba vs Transformer, same data) has not started.
5. **First SFT PPL (V2a) was not recorded.**

## 6. Engineering problems found

| Problem | Effect | Status |
|---|---|---|
| Official `generate` in `mamba-ssm` 2.3.2.post1 crashes on step-wise decoding (einops shape error) | Cannot generate on the CUDA path | Worked around with the torch backend. Training forward and backward are fine. |
| `mamba_ssm` Tilelang import chain crashes (`tvm_ffi` `__dict__` AttributeError) | Package fails to import | Patched `mamba3.py` to catch `Exception` instead of `ImportError`. Only the SISO Triton path is used. |
| Stopped pods whose host is full cannot restart | Run 1 checkpoints (`/workspace/ckpts/{cpt,sft,sft2}/last`) cannot be downloaded | Unresolved. Run 2 checkpoints were pulled with `runpodctl` while the pod was up. |
| Whole-org chunking aborts on a vendored `google-cloud-sdk` file where a secret survives redaction | Cannot chunk all repos in one pass | Chunked per repo with try/except. 2 repos lost. |
| Shell auto-appended `Co-authored-by: Cursor` trailers | Violates your instruction | History rewritten and force-pushed. No trailers in new commits. |

Local artifacts: `checkpoints/cpt-last.tar.gz` (667 MB), `checkpoints/sft-scaled.tar.gz` (667 MB). Neither is committed.

## 7. Cost and time

| Run | Pod | Time | Cost |
|---|---|---|---|
| Run 1 (Dec 3) | `mamba3-443-smoke`, US-NC-1 | about 4.7 hr | about $4.17 |
| Run 2 (Dec 4) | `mamba3-443-cpt-textbook-scale`, EU-RO-1 | about 1.35 hr | about $1.20 |
| Total | | about 6 hr | about $5.37 |

The $10 cap was respected. The 2–3 hour goal was not.

## 8. Why comprehension fails (diagnosis)

These are hypotheses ranked by how well the evidence supports them. None is proven yet, because section 5's measurements do not exist. Cheap tests for each are listed in section 9.

**H1. The model has never been taught to read prose about code, and 304 examples cannot teach it.** (most likely)
- The base checkpoint was trained on FineWeb-Edu web text. No code, no instructions, no question answering.
- CPT then moved it to **pure code**: 60M tokens of CodeParrot with no English prose beyond comments and docstrings. This likely eroded general language ability further.
- SFT has to teach, in 304 examples: read a prompt, locate the relevant part of a chunk, write fluent English explaining it, cite, and know when to abstain. A 443M model with no instruction tuning generally needs thousands to tens of thousands of examples for this, not hundreds.

**H2. SFT repeats a small set of unique answers until it memorizes them.**
- Each answer is unique and about 70 words. 12 epochs over 304 rows teaches the model to reproduce training answers, not to derive them from the chunk.
- 40 epochs made things worse (PPL 37.2), consistent with memorization plus forgetting.
- The loop in `mamba3/train/sft.py` uses batch size 1, no accumulation, and a constant learning rate (`min_lr=lr`). That is a noisy recipe for a small dataset.

**H3. Decoding has no loop protection.**
- `mamba3/mamba3_torch.py` offers top-k, top-p, and temperature only. There is no repetition penalty and no no-repeat n-gram block.
- Small models decoded greedily loop even when the underlying distribution is decent. Part of "loops" may be a decoding artifact, not a comprehension failure. This is unmeasured.

**H4. The training distribution is narrower than real use.**
- Every training and eval row has exactly one chunk, always correct, always rank 1, with a fixed score of 0.9. Real `retrieve()` returns several chunks, some irrelevant.
- This does not explain the current loops (the eval set has the same shape), but it will break the model when the real retriever feeds it.

**H5. The 443M size may be a ceiling.** Plausible but untested. Do not conclude this before H1 and H2 are addressed.

## 9. Recommended plan

Ordered so each step is cheap and each result decides the next step. Total budget for steps 1–4 is about $3–5 of GPU time.

### Step 1. Build the evaluation first (no GPU, about half a day)

Nothing else is trustworthy without it.

- Run all of V0, V1, V3, V4 on the 30 eval prompts and save the answers.
- Metrics per model, computed automatically:
  - answer-token loss and perplexity on the 30 eval rows
  - citation validity (does the answer end with a valid `[n]` that exists in the prompt)
  - abstention accuracy (abstains when it should and only then)
  - repetition rate (fraction of repeated 4-grams)
  - overlap with the reference answer (ROUGE-L, plus an LLM judge scoring faithfulness to the chunk 1–5)
- Add `--repetition-penalty` and `--no-repeat-ngram-size` to the torch generate path, and re-score V4 with them. This separates H3 from H1/H2 immediately.

### Step 2. Add a language and instruction stage between CPT and SFT (about $2 of GPU)

The missing skill is prose-about-code, not more code.

- **Replay:** mix about 10–20% general English text (FineWeb-Edu is already the base distribution) into CPT so the code model keeps its language ability.
- **Code-to-text pretraining pairs:** continue pretraining on natural pairs that already exist at scale: docstring ↔ function body, README text, commit messages, and the CDS repo markdown. This teaches mapping between code and English without hand-writing answers.

### Step 3. Scale the SFT data with a teacher model (the main fix)

Hand-written rows will not reach thousands.

- Use a strong LLM to generate question and answer pairs from the 219,682 CDS chunks: 3,000–10,000 rows. Each answer must be grounded in the chunk and end with its citation.
- Keep the 304 hand-reviewed rows as a **gold validation set and a seed for the teacher's style**, and keep the 30 eval rows untouched.
- Filter automatically: reject rows whose answer cites a missing source, contains tokens not supported by the chunk, or exceeds a length bound. Spot-check 100 by hand.
- Teacher outputs are also fluent and varied, which the single-author subagent text was not.
- Generate multiple question types per chunk: what does it do, how is it called, what are the inputs, why is this written this way, where is X defined.

### Step 4. Fix the SFT recipe and the data shape (small code changes)

- **Batch:** accumulate to an effective batch of 16–32. Add cosine decay instead of a constant learning rate.
- **Epochs:** 2–3 over the larger set, not 12 over a small one. Stop on held-out **answer loss**, not code PPL.
- **Multi-chunk prompts:** 2–5 chunks per prompt, with the gold chunk at a random rank and 1–3 distractors from the same repo. Train citations to point to the correct rank. Keep 10–15% abstention rows where no chunk is relevant.
- **Replay during SFT:** include a few percent of CPT code batches so code perplexity stops climbing.
- Keep full weights. LoRA is not needed here.

### Step 5. Decide with data (after steps 1–4)

| Outcome | Meaning | Next |
|---|---|---|
| Step 1 shows loops vanish with a repetition penalty and answers are reasonable | H3 was the main problem | Ship with decoding fixes. Move to the Transformer comparison. |
| Step 4 on thousands of examples fixes held-out answers | H1/H2: data scale | Continue to the Transformer comparison at the same data. |
| Step 4 on thousands of examples still fails | H5: capacity or architecture | Try `siso-893m` (about $1.5–2.5 for the same recipe) before declaring the 443M ceiling. |
| 893M also fails | Not a size issue | Run the Transformer baseline on identical data to see whether it is Mamba-3 specific. |

### Fallback if the model cannot explain reliably

The retrieval stack already returns the correct chunk. A safe product behavior that does not depend on generation quality is **extractive answering**: show the top reranked chunk with its path, plus a one-line template summary. Use the model's explanation only when it passes an automatic check (valid citation, not repetitive). This should be a design decision, not a surprise.

## 10. What I would not do

- Do not scale to 893M or 1.5B before steps 1–4. A bigger model on the same 304 rows will probably memorize them.
- Do not add more epochs. The data says that direction is worse.
- Do not judge SFT versions by code perplexity. It tells you if the model forgot code, not if it can explain.
- Do not use the Transformer comparison until the eval harness exists. Without metrics the comparison is anecdotes.

## 11. Reproducibility

- CPT: `uv run python -m mamba3.train.cpt --model siso-443m --data <packed> --out <ckpts> --token-budget 60000000` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, batch 2, accumulate 4, lr 2e-5.
- SFT: `uv run python -m mamba3.train.sft --model <ckpts>/cpt/last --data prompting_eval/sft_textbook_train_scaled.jsonl --out <ckpts>/sft --epochs 12 --lr 1e-5`.
- Perplexity: `uv run python -m mamba3.train.ppl --model <dir> --data <holdout packed>`.
- Related: `mamba3/FINETUNE.md` (plan and run record), `prompting_eval/sft_textbook_README.md`, `STATUS.md`.
