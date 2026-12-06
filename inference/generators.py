"""Pluggable generators for /ask: Mamba-3 CPT and a public Transformer twin.

Same RAG prompt; only the LM backend changes. CodeGen is off-the-shelf
(``Salesforce/codegen-350M-mono``) — no matched fine-tune.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import torch

from inference.decode_harness import HarnessConfig, looks_collapsed, postprocess
from mamba3 import TOKENIZER_ID, load_model

CODEGEN_ID = os.getenv("CODEGEN_MODEL", "Salesforce/codegen-350M-mono")
MAMBA_ID = os.getenv("MODEL_NAME", "siso-443m")
MAMBA_BACKEND = os.getenv("MODEL_BACKEND", "torch")
MAX_CONTEXT_TOKENS = 2048


@dataclass
class LoadedGenerator:
    key: str
    label: str
    model_id: str
    model: Any
    tokenizer: Any
    kind: str  # "mamba" | "hf"


def resolve_device_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return None, None


def synchronize_device(device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def load_mamba() -> LoadedGenerator:
    device, dtype = resolve_device_dtype()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    model = load_model(MAMBA_ID, backend=MAMBA_BACKEND, device=device, dtype=dtype)
    model.eval()
    return LoadedGenerator(
        key="mamba",
        label="Mamba-3 CPT",
        model_id=MAMBA_ID,
        model=model,
        tokenizer=tokenizer,
        kind="mamba",
    )


def load_codegen() -> LoadedGenerator:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, dtype = resolve_device_dtype()
    tokenizer = AutoTokenizer.from_pretrained(CODEGEN_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        CODEGEN_ID,
        torch_dtype=dtype or torch.float32,
    )
    if device:
        model.to(device)
    model.eval()
    return LoadedGenerator(
        key="codegen",
        label="CodeGen-350M-mono",
        model_id=CODEGEN_ID,
        model=model,
        tokenizer=tokenizer,
        kind="hf",
    )


def generate_text(
    gen: LoadedGenerator,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    harness: bool = True,
) -> dict[str, Any]:
    """Generate a continuation of ``prompt``. Returns answer + timing fields."""
    device = next(gen.model.parameters()).device
    cfg = HarnessConfig()
    input_ids = gen.tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    input_token_count = int(input_ids.shape[1])
    total_length = input_token_count + max_new_tokens
    if total_length > MAX_CONTEXT_TOKENS:
        raise ValueError(
            f"Prompt exceeds the {MAX_CONTEXT_TOKENS}-token context window "
            f"({input_token_count} + {max_new_tokens})."
        )

    synchronize_device(device)
    start = time.perf_counter()
    answer = ""
    output_token_count = 0

    if gen.kind == "mamba":
        for _ in range((cfg.max_retries + 1) if harness else 1):
            with torch.inference_mode():
                if harness:
                    out = gen.model.generate(
                        input_ids,
                        max_length=total_length,
                        top_k=cfg.top_k,
                        top_p=cfg.top_p,
                        temperature=cfg.temperature,
                        repetition_penalty=cfg.repetition_penalty,
                    )
                else:
                    out = gen.model.generate(input_ids, max_length=total_length, top_k=1)
            new = out[0, input_token_count:]
            raw = gen.tokenizer.decode(new, skip_special_tokens=True)
            answer = postprocess(raw, prompt, ngram=cfg.loop_ngram) if harness else raw
            output_token_count = int(new.numel())
            if not harness or not looks_collapsed(answer, prompt):
                break
    else:
        # HuggingFace CausalLM (CodeGen)
        for _ in range((cfg.max_retries + 1) if harness else 1):
            with torch.inference_mode():
                if harness:
                    out = gen.model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        top_k=cfg.top_k,
                        top_p=cfg.top_p,
                        temperature=cfg.temperature,
                        repetition_penalty=cfg.repetition_penalty,
                        pad_token_id=gen.tokenizer.pad_token_id,
                        eos_token_id=gen.tokenizer.eos_token_id,
                    )
                else:
                    out = gen.model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=gen.tokenizer.pad_token_id,
                        eos_token_id=gen.tokenizer.eos_token_id,
                    )
            new = out[0, input_token_count:]
            raw = gen.tokenizer.decode(new, skip_special_tokens=True)
            answer = postprocess(raw, prompt, ngram=cfg.loop_ngram) if harness else raw
            output_token_count = int(new.numel())
            if not harness or not looks_collapsed(answer, prompt):
                break

    synchronize_device(device)
    elapsed = time.perf_counter() - start
    return {
        "answer": answer,
        "model": f"{gen.label} ({gen.model_id})",
        "generation_latency_ms": round(elapsed * 1000, 2),
        "output_tokens": output_token_count,
        "tokens_per_second": round(output_token_count / elapsed if elapsed else 0, 2),
    }
