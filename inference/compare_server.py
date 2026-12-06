"""Throwaway multi-model compare UI for CPT vs SFT vs base failure modes.

  MODEL_BACKEND=torch uvicorn inference.compare_server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from inference.decode_harness import (
    HarnessConfig,
    looks_collapsed,
    postprocess,
    wrap_prompt,
)
from mamba3 import TOKENIZER_ID, load_model

BACKEND = os.getenv("MODEL_BACKEND", "torch")
CKPT_ROOT = Path(os.getenv("CKPT_ROOT", "/workspace/ckpts"))

# id -> HF id or local directory
MODEL_SPECS = {
    "base": os.getenv("MODEL_BASE", "siso-443m"),
    "cpt": os.getenv("MODEL_CPT", str(CKPT_ROOT / "cpt" / "last")),
    "sft": os.getenv("MODEL_SFT", str(CKPT_ROOT / "sft" / "last")),
}

models: dict[str, object] = {}
tokenizer = None
lock = threading.Lock()
default_harness = HarnessConfig()


def _dtype_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return None, None


def _is_hub_spec(spec: str) -> bool:
    return spec.startswith(("siso-", "mimo-", "state-spaces/"))


def _load_one(spec: str):
    device, dtype = _dtype_device()
    if _is_hub_spec(spec) or Path(spec).is_dir():
        return load_model(spec, backend=BACKEND, device=device, dtype=dtype)
    raise FileNotFoundError(spec)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer
    print("Loading tokenizer…", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    for mid, spec in MODEL_SPECS.items():
        if not _is_hub_spec(spec) and not Path(spec).is_dir():
            print(f"skip {mid}: missing {spec}", flush=True)
            continue
        try:
            print(f"Loading {mid} from {spec}…", flush=True)
            models[mid] = _load_one(spec)
            print(f"  {mid} ready", flush=True)
        except Exception as exc:
            print(f"skip {mid}: {exc}", flush=True)
    if not models:
        raise RuntimeError("No models loaded")
    print("compare UI ready:", sorted(models), flush=True)
    yield
    models.clear()


app = FastAPI(title="Mamba-3 compare (throwaway)", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    model: str = Field(default="cpt")
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    top_k: int | None = None
    top_p: float | None = None
    temperature: float | None = None
    repetition_penalty: float | None = None
    wrap_template: bool | None = None
    max_retries: int | None = None
    raw: bool = False


class GenerateResponse(BaseModel):
    text: str
    model: str
    model_id: str
    output_tokens: int
    tokens_per_second: float
    latency_ms: float
    attempts: int
    harness: bool


@app.get("/health")
def health():
    return {
        "status": "ready" if models and tokenizer else "loading",
        "models": {
            mid: MODEL_SPECS[mid]
            for mid in sorted(models)
        },
        "available": sorted(models),
        "missing": sorted(set(MODEL_SPECS) - set(models)),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return COMPARE_HTML


def _cfg(req: GenerateRequest) -> HarnessConfig:
    return HarnessConfig(
        top_k=default_harness.top_k if req.top_k is None else req.top_k,
        top_p=default_harness.top_p if req.top_p is None else req.top_p,
        temperature=(
            default_harness.temperature if req.temperature is None else req.temperature
        ),
        repetition_penalty=(
            default_harness.repetition_penalty
            if req.repetition_penalty is None
            else req.repetition_penalty
        ),
        max_retries=(
            default_harness.max_retries if req.max_retries is None else req.max_retries
        ),
        wrap_template=(
            default_harness.wrap_template
            if req.wrap_template is None
            else req.wrap_template
        ),
    )


def _decode_once(model, prompt: str, max_new_tokens: int, cfg: HarnessConfig, *, greedy: bool):
    device = next(model.parameters()).device
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    with torch.inference_mode():
        if greedy:
            out = model.generate(ids, max_length=ids.shape[1] + max_new_tokens, top_k=1)
        else:
            out = model.generate(
                ids,
                max_length=ids.shape[1] + max_new_tokens,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
                temperature=cfg.temperature,
                repetition_penalty=cfg.repetition_penalty,
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    new = out[0, ids.shape[1] :]
    return tokenizer.decode(new, skip_special_tokens=True), int(new.numel())


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if tokenizer is None or not models:
        raise HTTPException(503, "models not ready")
    if req.model not in models:
        raise HTTPException(
            400,
            f"model {req.model!r} not loaded; available={sorted(models)}",
        )
    model = models[req.model]
    cfg = _cfg(req)
    with lock:
        t0 = time.perf_counter()
        attempts = 0
        best_text = ""
        best_tokens = 0
        if req.raw:
            attempts = 1
            best_text, best_tokens = _decode_once(
                model, req.prompt, req.max_new_tokens, cfg, greedy=True
            )
            harness_used = False
        else:
            harness_used = True
            model_prompt = wrap_prompt(req.prompt, enabled=cfg.wrap_template)
            for attempt in range(cfg.max_retries + 1):
                attempts = attempt + 1
                text, n_tokens = _decode_once(
                    model, model_prompt, req.max_new_tokens, cfg, greedy=False
                )
                text = postprocess(text, req.prompt, ngram=cfg.loop_ngram)
                best_text, best_tokens = text, n_tokens
                if not looks_collapsed(text, req.prompt):
                    break
        elapsed = time.perf_counter() - t0
        return GenerateResponse(
            text=best_text,
            model=MODEL_SPECS[req.model],
            model_id=req.model,
            output_tokens=best_tokens,
            tokens_per_second=round(best_tokens / elapsed if elapsed else 0, 2),
            latency_ms=round(elapsed * 1000, 2),
            attempts=attempts,
            harness=harness_used,
        )


COMPARE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Mamba-3 failure compare</title>
<style>
  :root {
    --bg: #12141a;
    --panel: #1a1d26;
    --ink: #e8e6e1;
    --muted: #9a958c;
    --line: #2c3140;
    --accent: #6ec8b0;
    --warn: #d4a27f;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font: 15px/1.45 "IBM Plex Sans", "Segoe UI", sans-serif;
    background:
      radial-gradient(900px 400px at 10% -10%, #243044 0%, transparent 55%),
      var(--bg);
    color: var(--ink);
    min-height: 100vh;
  }
  main {
    max-width: 1100px;
    margin: 0 auto;
    padding: 28px 20px 64px;
  }
  h1 {
    font: 600 28px/1.2 "IBM Plex Serif", Georgia, serif;
    margin: 0 0 6px;
    letter-spacing: -0.02em;
  }
  .sub { color: var(--muted); margin-bottom: 22px; }
  .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: end; margin-bottom: 12px; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  input, select, textarea, button {
    font: inherit; color: var(--ink);
    background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
  }
  input, select { padding: 8px 10px; min-width: 120px; }
  textarea {
    width: 100%; min-height: 110px; padding: 12px; resize: vertical;
    border-radius: 8px;
  }
  button {
    padding: 10px 16px; cursor: pointer; background: var(--accent); color: #0d1513;
    border: none; font-weight: 600;
  }
  button:disabled { opacity: 0.5; cursor: wait; }
  button.ghost { background: transparent; color: var(--ink); border: 1px solid var(--line); }
  .checks { display: flex; gap: 16px; flex-wrap: wrap; margin: 8px 0 16px; }
  .checks label { flex-direction: row; align-items: center; text-transform: none; letter-spacing: 0; font-size: 14px; color: var(--ink); gap: 8px; }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 14px;
    margin-top: 18px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 14px 14px 16px;
    min-height: 180px;
  }
  .card h2 {
    margin: 0 0 8px;
    font-size: 14px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--accent);
  }
  .meta { font-size: 12px; color: var(--muted); margin-bottom: 10px; }
  .out {
    white-space: pre-wrap;
    word-break: break-word;
    font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-size: 13px;
    line-height: 1.5;
  }
  .err { color: var(--warn); }
  .status { font-size: 13px; color: var(--muted); margin-top: 8px; }
</style>
</head>
<body>
<main>
  <h1>Mamba-3 failure compare</h1>
  <p class="sub">Throwaway UI — same prompt against base / CPT / SFT. No RAG.</p>

  <label style="width:100%">Prompt
    <textarea id="prompt">Cornell Data Science is</textarea>
  </label>

  <div class="row">
    <label>Max new tokens
      <input id="tokens" type="number" value="64" min="1" max="256" />
    </label>
    <button id="runOne" class="ghost" type="button">Run selected</button>
    <button id="runAll" type="button">Run all loaded</button>
  </div>

  <div class="checks">
    <label><input type="checkbox" id="m_base" checked /> base (siso-443m)</label>
    <label><input type="checkbox" id="m_cpt" checked /> cpt</label>
    <label><input type="checkbox" id="m_sft" checked /> sft</label>
    <label><input type="checkbox" id="raw" /> raw greedy (no harness)</label>
  </div>

  <p class="status" id="health">checking models…</p>
  <div class="grid" id="grid"></div>
</main>
<script>
const cards = {};
const available = new Set();

function ensureCard(id) {
  if (cards[id]) return cards[id];
  const el = document.createElement("div");
  el.className = "card";
  el.innerHTML = `<h2>${id}</h2><div class="meta" data-meta></div><div class="out" data-out>—</div>`;
  document.getElementById("grid").appendChild(el);
  cards[id] = el;
  return el;
}

async function refreshHealth() {
  const h = await fetch("/health").then(r => r.json());
  available.clear();
  (h.available || []).forEach(m => available.add(m));
  const miss = (h.missing || []).join(", ") || "none";
  document.getElementById("health").textContent =
    `loaded: ${(h.available||[]).join(", ") || "none"} · missing: ${miss}`;
  ["base","cpt","sft"].forEach(id => {
    ensureCard(id);
    const out = cards[id].querySelector("[data-out]");
    if (!available.has(id)) out.textContent = "(not loaded on this pod)";
  });
}

async function generate(model) {
  const el = ensureCard(model);
  const out = el.querySelector("[data-out]");
  const meta = el.querySelector("[data-meta]");
  out.textContent = "generating…";
  out.classList.remove("err");
  meta.textContent = "";
  const body = {
    prompt: document.getElementById("prompt").value,
    model,
    max_new_tokens: Number(document.getElementById("tokens").value) || 64,
    raw: document.getElementById("raw").checked,
  };
  try {
    const r = await fetch("/generate", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify(body),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || JSON.stringify(j));
    out.textContent = j.text || "(empty)";
    meta.textContent = `${j.latency_ms} ms · ${j.tokens_per_second} tok/s · attempts ${j.attempts} · harness ${j.harness}`;
  } catch (e) {
    out.classList.add("err");
    out.textContent = String(e.message || e);
  }
}

function selectedModels() {
  return ["base","cpt","sft"].filter(id => {
    const box = document.getElementById("m_" + id);
    return box && box.checked && available.has(id);
  });
}

document.getElementById("runOne").onclick = async () => {
  const ms = selectedModels();
  if (!ms.length) return alert("Select at least one loaded model");
  for (const m of ms) await generate(m);
};
document.getElementById("runAll").onclick = async () => {
  const ms = [...available];
  if (!ms.length) return;
  document.getElementById("runAll").disabled = true;
  await Promise.all(ms.map(generate));
  document.getElementById("runAll").disabled = false;
};

refreshHealth().catch(e => {
  document.getElementById("health").textContent = "health failed: " + e;
});
</script>
</body>
</html>
"""
