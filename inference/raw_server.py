"""Minimal /generate for raw prompts (no RAG), with a small decode harness."""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from inference.decode_harness import (
    HarnessConfig,
    looks_collapsed,
    postprocess,
    wrap_prompt,
)
from mamba3 import TOKENIZER_ID, load_model

MODEL_NAME = os.getenv("MODEL_NAME", "/workspace/ckpts/cpt/last")
BACKEND = os.getenv("MODEL_BACKEND", "torch")

model = None
tokenizer = None
lock = threading.Lock()
default_harness = HarnessConfig()


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    top_k: int | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    temperature: float | None = Field(default=None, gt=0.0)
    repetition_penalty: float | None = Field(default=None, ge=1.0)
    wrap_template: bool | None = None
    max_retries: int | None = Field(default=None, ge=0, le=5)
    # Escape hatch: greedy no-harness decode (old behavior).
    raw: bool = False


class GenerateResponse(BaseModel):
    text: str
    model: str
    output_tokens: int
    tokens_per_second: float
    latency_ms: float
    attempts: int
    harness: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    print(f"Loading {MODEL_NAME} backend={BACKEND}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    dtype = torch.bfloat16 if torch.cuda.is_available() else None
    device = "cuda" if torch.cuda.is_available() else None
    model = load_model(MODEL_NAME, backend=BACKEND, device=device, dtype=dtype)
    model.eval()
    print("ready", flush=True)
    yield
    model = None
    tokenizer = None


app = FastAPI(title="Mamba-3 CPT raw inference", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ready" if model is not None else "loading",
        "model": MODEL_NAME,
        "backend": BACKEND,
        "harness_defaults": {
            "top_k": default_harness.top_k,
            "top_p": default_harness.top_p,
            "temperature": default_harness.temperature,
            "repetition_penalty": default_harness.repetition_penalty,
            "max_retries": default_harness.max_retries,
            "wrap_template": default_harness.wrap_template,
        },
    }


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


def _decode_once(prompt: str, max_new_tokens: int, cfg: HarnessConfig, *, greedy: bool) -> tuple[str, int]:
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
    text = tokenizer.decode(new, skip_special_tokens=True)
    return text, int(new.numel())


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if model is None or tokenizer is None:
        raise HTTPException(503, "model not ready")

    cfg = _cfg(req)
    with lock:
        t0 = time.perf_counter()
        attempts = 0
        best_text = ""
        best_tokens = 0

        if req.raw:
            attempts = 1
            best_text, best_tokens = _decode_once(
                req.prompt, req.max_new_tokens, cfg, greedy=True
            )
            harness_used = False
        else:
            harness_used = True
            model_prompt = wrap_prompt(req.prompt, enabled=cfg.wrap_template)
            for attempt in range(cfg.max_retries + 1):
                attempts = attempt + 1
                text, n_tokens = _decode_once(
                    model_prompt, req.max_new_tokens, cfg, greedy=False
                )
                text = postprocess(text, req.prompt, ngram=cfg.loop_ngram)
                best_text, best_tokens = text, n_tokens
                if not looks_collapsed(text, req.prompt):
                    break

        elapsed = time.perf_counter() - t0
        return GenerateResponse(
            text=best_text,
            model=MODEL_NAME,
            output_tokens=best_tokens,
            tokens_per_second=round(best_tokens / elapsed if elapsed else 0, 2),
            latency_ms=round(elapsed * 1000, 2),
            attempts=attempts,
            harness=harness_used,
        )
