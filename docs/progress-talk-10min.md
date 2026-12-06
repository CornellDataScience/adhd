---
marp: true
paginate: true
size: 16:9
title: ADHD — Mamba-3 RAG Progress
author: Cornell Data Science
theme: default
style: |
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Serif:wght@500;600&family=IBM+Plex+Mono:wght@450;500&display=swap');
  section {
    font-family: "IBM Plex Sans", system-ui, sans-serif;
    background: #f7f5f1;
    color: #1a1c1f;
    padding: 40px 52px;
    font-size: 26px;
    line-height: 1.35;
  }
  h1, h2 {
    font-family: "IBM Plex Serif", Georgia, serif;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #12141a;
    margin: 0 0 0.35em;
  }
  h1 { font-size: 40px; }
  h2 { font-size: 32px; }
  code, pre {
    font-family: "IBM Plex Mono", ui-monospace, monospace;
  }
  pre {
    background: #1a2422;
    color: #e8e4dc;
    border-radius: 8px;
    font-size: 15px;
    line-height: 1.45;
    padding: 18px 20px;
    margin: 12px 0 0;
  }
  table { font-size: 20px; width: 100%; border-collapse: collapse; }
  th { background: #e4ddd2; text-align: left; }
  td, th { padding: 7px 10px; border-bottom: 1px solid #d4cdc2; vertical-align: top; }
  strong { color: #0d3d36; }
  ul { margin: 0.3em 0; }
  li { margin: 0.2em 0; }
  .eyebrow {
    font-family: "IBM Plex Mono", monospace;
    font-size: 14px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0d5c4d;
    margin-bottom: 8px;
  }
  .muted { color: #5c5852; font-size: 20px; }
  .punch { font-size: 28px; margin-top: 18px; }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; align-items: start; }
  .card {
    background: #fff;
    border: 1px solid #d4cdc2;
    border-radius: 8px;
    padding: 14px 16px;
    font-size: 21px;
  }
  .card h3 {
    font-family: "IBM Plex Sans", sans-serif;
    font-size: 14px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #0d5c4d;
    margin: 0 0 8px;
  }
  .flow {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-top: 14px;
    font-size: 17px;
  }
  .box {
    background: #1a2422;
    color: #f3efe7;
    padding: 10px 14px;
    border-radius: 6px;
    font-family: "IBM Plex Mono", monospace;
    font-size: 15px;
  }
  .box.accent { background: #0d5c4d; }
  .box.soft { background: #e4ddd2; color: #1a1c1f; }
  .arrow { color: #0d5c4d; font-weight: 700; font-size: 22px; }
  section.title {
    background: linear-gradient(145deg, #1a2422 0%, #243530 50%, #1a2422 100%);
    color: #f3efe7;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
  }
  section.title h1 { color: #f7f5f1; font-size: 44px; }
  section.title p { color: #c5c0b5; font-size: 22px; }
  section.title .eyebrow { color: #7dbeb0; }
  section.diagram { padding-top: 36px; }
  section.demo {
    background: #1a2422;
    color: #f7f5f1;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
  }
  section.demo h1 { color: #f7f5f1; font-size: 64px; margin: 0; }
  section.demo p { color: #9a958c; font-size: 22px; margin-top: 12px; max-width: 34em; }
  section.takeaway {
    background: #f7f5f1;
  }
  section.dense {
    padding: 32px 44px;
    font-size: 20px;
  }
  section.dense h2 { font-size: 28px; margin-bottom: 0.25em; }
  section.dense table { font-size: 15px; }
  section.dense td, section.dense th { padding: 4px 8px; }
  section.dense .muted { font-size: 15px; margin-top: 8px; }
  footer { font-size: 13px; color: #8a857c; }
---

<!-- _class: title -->

<div class="eyebrow">Cornell Data Science · ~10 min</div>

# ADHD: Mamba-3 RAG

Ask questions about CDS repos and get answers with citations, using a small Mamba model.

<p>Background · How it works · What we trained · Demo · What we learned</p>

---

## Transformers vs Mamba

<div class="cols">
<div class="card">

### Transformers
- Each token can look at every earlier token
- Usually strong, but cost grows roughly with length²
- What most chat / code models use

</div>
<div class="card">

### State-space models (Mamba)
- Keep a fixed-size state of the past and update it as you go
- Cost grows closer to linear in length
- Useful when you care about long context on a smaller GPU

</div>
</div>

<br>

We use **Mamba-3 SISO, 443M parameters**. It still predicts the next token; the internals are just different.  
The public checkpoint was trained on **web text**, not code, so we had to adapt it.

<div class="muted">Question for us: is this a sensible generator for a CDS repo assistant on a limited budget?</div>

---

## What we’re building

Help people ask about Cornell Data Science GitHub projects:

1. Index the public repos  
2. Find the chunks that match a question  
3. Write a short answer that points at those chunks, or say it doesn’t know  

We’re also asking how **Mamba-3** stacks up against a similar-sized **Transformer** when the retrieval and prompt stay the same.

<div class="muted">In the demo, CodeGen-350M runs on that same <code>/ask</code> path. We did not fine-tune a matching Transformer.</div>

---

<!-- _class: diagram -->

## Pipeline

<div class="flow">
  <span class="box">CDS GitHub</span><span class="arrow">→</span>
  <span class="box">Ingest / chunk</span><span class="arrow">→</span>
  <span class="box">Embed</span><span class="arrow">→</span>
  <span class="box soft">Postgres</span>
</div>
<div class="flow">
  <span class="box soft">Question</span><span class="arrow">→</span>
  <span class="box">Retrieve</span><span class="arrow">→</span>
  <span class="box">RAG prompt</span><span class="arrow">→</span>
  <span class="box accent">Generator</span><span class="arrow">→</span>
  <span class="box accent">Answer + citations</span>
</div>

<pre>
ingest    crawl → filter → gitleaks → tree-sitter (~200–350 tok) · ~219k chunks
embed     Qwen3-Embedding-0.6B → 1024-d in pgvector          (we leave this alone)
retrieve  BM25 + cosine → RRF → Qwen rerank (top 20 → k)     (we leave this alone)
generate  sources [1]…[k] + question → Mamba CPT or CodeGen  (this is what we train)
</pre>

---

## Stages in plain terms

| Stage | What it does |
|---|---|
| **Chunk** | Split files into pieces sized for the Llama-3.1 tokenizer |
| **Embed** | Store a vector per chunk (off-the-shelf Qwen model) |
| **Retrieve** | Keyword search + vector search, then a reranker |
| **Prompt** | Stick the top chunks in as `[1]`, `[2]`, … |
| **Generate** | Model writes the answer and should cite or give up |

We only train the generator. If the text looks broken or looped, we show the **sources** and skip the bad answer.

---

<!-- _class: diagram -->

## How we trained the generator

<div class="flow">
  <span class="box">Hub base<br/>siso-443m</span><span class="arrow">→</span>
  <span class="box accent">CPT<br/>CodeParrot</span><span class="arrow">→</span>
  <span class="box accent">cpt/last<br/>use this</span><span class="arrow">→</span>
  <span class="box soft">SFT<br/>CDS Q&A</span><span class="arrow">→</span>
  <span class="box soft">sft/*<br/>skip for now</span>
</div>

<pre>
CPT   keep predicting next tokens on raw code · ~60M tokens · full weights · no LoRA · 4090
SFT   question + chunk → short cited answer · we tried up to 304 examples

Held-out code perplexity:   52.08 (base)  →  27.25 (after CPT)
Same number on a second pod with the same recipe.
</pre>

---

<!-- _class: dense -->

## Training & stack — nitty gritty

| Piece | Detail |
|---|---|
| **Model** | `mamba3-siso-443m` · `d_model=1024` · 24 layers · no attention · tokenizer `Llama-3.1-8B` (128k) |
| **CPT** | CodeParrot-clean · **60M** tokens of **75M** packed · batch 2×2048, accum 4 · lr 2e-5→2e-6 cosine · **3,663** steps · full weights, bf16, **no LoRA** · ~21.5k tok/s on **RTX 4090** |
| **CPT time / $** | ~**1.3–4.7 hr**/run · two pods · **~$5.37** total · PPL **52.08 → 27.25** (reproduced) |
| **SFT (not shipped)** | 48 → 124 → **304** cited Q&A rows · up to 40 epochs · format `[1]` yes, comprehension no · demo uses **CPT only** |
| **Corpus** | **119**/140 CDS repos crawled · **117** chunked · **~219k** chunks (~200–350 tok, tree-sitter + gitleaks) |
| **DB** | Remote **Postgres + pgvector** (Supabase) · `chunks` table · `embedding vector(1024)` · load text then embed job |
| **Embed / rerank** | Frozen **Qwen3-Embedding-0.6B** (1024-d, L2) · **Qwen3-Reranker-0.6B** · not trained by us |
| **Retrieve** | BM25 ∪ cosine (top 50) → **RRF** → rerank top 20 → **k=3** · always filter `repos=` (full table times out) |
| **Serve** | Runpod **A40** · CPT on volume · `/ask` = retrieve → RAG prompt → generate · collapse gate → citations |

<div class="muted">We train only the generator. Embedder, reranker, and DB schema stay off-the-shelf.</div>

---

## What actually moved

<div class="cols">
<div class="card">

### Continued pretraining (CPT)
- Starting model barely knew code
- Same holdout set: perplexity **52 → 27**
- Ran the recipe again on another pod, got **27.25** again
- Good for a 443M model; not claiming state of the art

</div>
<div class="card">

### Supervised fine-tuning (SFT)
- Tried 48, then 124, then 304 examples
- Sometimes picks up `[1]` citations
- Still loops and gives thin answers
- Training longer made code perplexity worse (~37)
- We’re not using SFT in the demo

</div>
</div>

<div class="punch muted">Adding more of those small Q&A rows didn’t fix it.</div>

---

## Numbers side by side

Perplexity is on **our** CodeParrot holdout. CodeGen is a public model we didn’t train the same way, so don’t compare its PPL to ours.

| | **Mamba base** | **Mamba CPT** | **Mamba SFT** | **CodeGen-350M** |
|---|---|---|---|---|
| **Size** | 443M SSM | 443M SSM | 443M SSM | 350M Transformer |
| **Code data** | web only | +60M CPT | + small SFT | lots of public Python |
| **Our code PPL** | 52.08 | **27.25** | ~28–29 | different eval |
| **Use in demo?** | no | **yes** | no | baseline on same RAG |

Same retrieve + prompt for both models in the UI. That keeps the comparison honest. It does **not** mean Mamba is better at chat than Transformers.

---

<!-- _class: demo -->

# Demo

<p>Same questions on Mamba CPT and CodeGen. Look at the cited files first; the written answer is still shaky.</p>

---

<!-- _class: takeaway -->

## What we learned

1. CPT helped: held-out code perplexity went from **52 to 27**. That’s the clear training result.  
2. Retrieval is doing a lot of the work. The right files usually show up.  
3. Neither small generator answers reliably yet. When the text falls apart, we fall back to sources.  
4. Putting CodeGen on the same path is a serving check, not proof that one architecture wins.

<div class="punch">For now we run <strong>CPT + RAG</strong>, and we hide bad generations. Better Q&A training is still open.</div>

---

## What’s next

| Done / in progress | Still to do |
|---|---|
| CPT checkpoint and live `/ask` with two models | A real ~50-question eval |
| Small demo repo filter (don’t query the whole table) | Better SFT, or stick with CPT + RAG |
| Basic checks so looped answers don’t get shown | Train a Transformer the same way as CPT if we want that comparison |
