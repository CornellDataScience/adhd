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

A small Mamba model that answers questions about our CDS repos, with links back to the code.

<p>Background · Pipeline · Who built what · Training · Demo · Takeaways</p>

---

## Transformers vs Mamba

<div class="cols">
<div class="card">

### Transformers
- Every token can look at every earlier token
- Works well; compute grows roughly with length squared
- What most chat and code models use today

</div>
<div class="card">

### Mamba / state-space models
- Summarize the past into a fixed-size state and update it token by token
- Cost grows closer to linear in length
- Nice when you want longer context without a huge GPU bill

</div>
</div>

<br>

We’re on **Mamba-3, about 443M parameters** (SISO). Same job as any LM: predict the next token.  
The downloadable weights were trained on **web text**, not code, so plain generation on repos was pretty bad until we adapted them.

<div class="muted">Can a model this size be useful for a CDS codebase assistant without burning a fortune on GPUs?</div>

---

## Goal

We want something people can ask about CDS GitHub projects:

1. Index the public repos  
2. Pull the chunks that look relevant  
3. Answer briefly and point at those chunks — or say we don’t know  

There’s also a research angle: how does **Mamba-3** compare to a similar-sized **Transformer** if retrieve + prompt stay the same?

<div class="muted">Demo includes public CodeGen-350M on the same <code>/ask</code> API. We didn’t train a matching Transformer ourselves.</div>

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
embed     Qwen3-Embedding-0.6B → 1024-d in pgvector          (unchanged)
retrieve  BM25 + cosine → RRF → Qwen rerank (top 20 → k)     (unchanged)
generate  sources [1]…[k] + question → Mamba CPT or CodeGen  (we train Mamba)
</pre>

---

## What each piece does

| Stage | What it does |
|---|---|
| **Chunk** | Cut files into pieces that fit the Llama-3.1 tokenizer budget |
| **Embed** | One vector per chunk (Qwen model; we didn’t train it) |
| **Retrieve** | Keyword search + vectors, then a second-pass reranker |
| **Prompt** | Drop the top chunks in as `[1]`, `[2]`, … |
| **Generate** | Model writes the answer; ideally cites or bails |

We only train the generator. If the answer looks like garbage or a loop, we show the **sources** instead.

---

## Who built the serving pieces

<div class="cols">
<div class="card">

### Rahi
- FastAPI app around Mamba-3 (`/generate`, `/health`)
- Plugged BM25 retrieval into that service
- Chunks go into the prompt; we keep source info and timing
- Started moving inference toward a GPU pod (RunPod) instead of only laptops

</div>
<div class="card">

### Andy
- Chat UI that sits on the CDS projects page
- Frontend calls `/ask`, so search + generate + UI show up as one chatbot

</div>
</div>

<div class="muted">Since then: CPT checkpoint on an A40, switch between Mamba and CodeGen, and filters so bad answers don’t get shown raw.</div>

---

<!-- _class: diagram -->

## Training the generator

<div class="flow">
  <span class="box">Hub base<br/>siso-443m</span><span class="arrow">→</span>
  <span class="box accent">CPT<br/>CodeParrot</span><span class="arrow">→</span>
  <span class="box accent">cpt/last<br/>use this</span><span class="arrow">→</span>
  <span class="box soft">SFT<br/>CDS Q&A</span><span class="arrow">→</span>
  <span class="box soft">sft/*<br/>not ready</span>
</div>

<pre>
CPT   next-token on raw code · ~60M tokens · full weights · no LoRA · 4090
SFT   question + one chunk → short cited answer · we got up to 304 examples

Held-out code perplexity:   52.08 (base)  →  27.25 (after CPT)
Same recipe on a second pod gave 27.25 again.
</pre>

---

<!-- _class: dense -->

## Training & stack details

| Piece | Detail |
|---|---|
| **Model** | `mamba3-siso-443m` · `d_model=1024` · 24 layers · no attention · tokenizer `Llama-3.1-8B` |
| **CPT** | CodeParrot-clean · **60M** of **75M** packed tokens · batch 2×2048, accum 4 · lr 2e-5→2e-6 · **3,663** steps · bf16 · ~21.5k tok/s on a **4090** |
| **Time / $** | Roughly **1–5 hours** per CPT run · two pods · about **$5.40** · PPL **52 → 27** twice |
| **SFT** | 48 → 124 → **304** rows · learned `[1]` sometimes · still looped · demo uses **CPT**, not SFT |
| **Corpus** | **119** repos cloned · **117** chunked · **~219k** chunks |
| **DB** | Postgres + pgvector (Supabase) · 1024-d embeddings |
| **Embed / rerank** | Qwen3 embedding + reranker · frozen |
| **Retrieve** | BM25 + cosine → merge → rerank · always pass a repo list (full table is too slow) |
| **Serve** | RunPod **A40** · `/ask` does retrieve → prompt → generate |

<div class="muted">Embedder and reranker stay as downloaded. We only trained the Mamba generator.</div>

---

## CPT vs SFT

<div class="cols">
<div class="card">

### CPT (this worked)
- Base model didn’t really know code
- Same holdout: perplexity **52 → 27**
- Reran on another pod, got **27.25** again
- Solid for 443M; not claiming SOTA

</div>
<div class="card">

### SFT (not ready)
- 48, then 124, then 304 examples
- Sometimes emits `[1]`
- Answers still loop or stay vague
- Longer training made code PPL worse (~37)
- Not in the demo

</div>
</div>

<div class="punch muted">More of those small Q&A rows didn’t fix the explanations.</div>

---

## How we compare to CodeGen

PPL below is on **our** CodeParrot holdout. CodeGen is a public model; don’t mix its scores with ours.

| | **Mamba base** | **Mamba CPT** | **Mamba SFT** | **CodeGen-350M** |
|---|---|---|---|---|
| **Size** | 443M SSM | 443M SSM | 443M SSM | 350M Transformer |
| **Code data** | web | +60M CPT | + small SFT | lots of public Python |
| **Our code PPL** | 52.08 | **27.25** | ~28–29 | different setup |
| **In the demo?** | no | **yes** | no | yes, same RAG path |

Same retrieve and prompt for both in the UI. That’s a fair side-by-side for the demo. It doesn’t mean Mamba beats Transformers in general.

---

<!-- _class: demo -->

# Demo

<p>Ask the same question on Mamba CPT and CodeGen. Check the cited files first — the written answers are still hit or miss.</p>

---

<!-- _class: takeaway -->

## What we learned

1. CPT actually helped: code perplexity went from **52 to 27**.  
2. Retrieval is doing most of the useful work right now.  
3. Both small generators still mess up a lot; we fall back to sources when that happens.  
4. CodeGen on the same path is for a fair demo, not to crown a winner architecture.

<div class="punch">Today: <strong>CPT + RAG</strong>, and don’t show broken generations. Better Q&A fine-tuning is still TODO.</div>

---

<!-- _class: demo -->

# Thanks

<p>Questions welcome</p>
