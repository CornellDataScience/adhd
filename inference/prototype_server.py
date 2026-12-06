
"""FastAPI inference server for the CDS Mamba-3 RAG assistant."""

import os
import threading
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from inference.ask import load_project_env, public_error, resolve_repos, run_ask
from inference.generators import generate_text, load_codegen, load_mamba
from inference.rag_prompt import build_rag_prompt, extract_sources


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_NAME = os.getenv("MODEL_NAME", "siso-443m")
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "torch")
# Comma list: mamba, codegen. Default both on GPU hosts.
_DEFAULT_GENERATORS = "mamba,codegen" if torch.cuda.is_available() else "mamba"
LOAD_GENERATORS = [
    part.strip().lower()
    for part in os.getenv("LOAD_GENERATORS", _DEFAULT_GENERATORS).split(",")
    if part.strip()
]
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://127.0.0.1:3000,http://localhost:3000,http://127.0.0.1:3001,http://localhost:3001,null",
    ).split(",")
    if origin.strip()
]

generators: dict = {}
model_errors: dict[str, str] = {}
model_loading = False

# Only one generation request executes at a time.
generation_lock = threading.Lock()


def _model_load_enabled() -> bool:
    """Load weights only when asked, or automatically on CUDA (the inference pod).

    Default is off on CPU/MPS so a laptop uvicorn never pulls Mamba + Qwen into RAM.
    Set ``LOAD_MODEL=1`` to force a load, or ``LOAD_MODEL=0`` to keep retrieval-only
    even on a GPU host.
    """
    raw = os.getenv("LOAD_MODEL")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in {"0", "false", "no", "off"}
    return torch.cuda.is_available()


def _load_model_background() -> None:
    """Load configured generators off the request path so /ask can retrieve immediately."""
    global model_loading

    model_loading = True
    loaders = {
        "mamba": load_mamba,
        "codegen": load_codegen,
    }
    try:
        for key in LOAD_GENERATORS:
            if key not in loaders:
                print(f"skip unknown generator {key!r}")
                continue
            try:
                print(f"Loading generator {key}…")
                loaded = loaders[key]()
                with generation_lock:
                    generators[key] = loaded
                print(f"  {key} ready ({loaded.model_id})")
            except Exception as exc:
                model_errors[key] = public_error(exc)
                print(f"  {key} failed: {model_errors[key]}")
    finally:
        model_loading = False


# --------------------------------------------------
# Retrieval contract models
# --------------------------------------------------

class RetrievalChunk(BaseModel):
    id: str
    repo: str
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    symbol: str | None
    language: str

    kind: Literal[
        "code",
        "doc",
        "readme",
        "file_tree",
        "file_summary",
    ]

    commit_sha: str
    source_url: str
    file_hash: str
    token_count: int = Field(ge=1)
    text: str

    model_config = {"extra": "forbid"}


class RetrievalResult(BaseModel):
    rank: int = Field(ge=1)
    score: float
    chunk: RetrievalChunk

    model_config = {"extra": "forbid"}


class RetrievalTiming(BaseModel):
    embed: float = Field(ge=0)
    search: float = Field(ge=0)
    rerank: float = Field(ge=0)

    model_config = {"extra": "forbid"}


# --------------------------------------------------
# API request and response models
# --------------------------------------------------

class GenerateRequest(BaseModel):
    question: str = Field(min_length=1)

    results: list[RetrievalResult] = Field(
        max_length=30
    )

    timing_ms: RetrievalTiming

    max_new_tokens: int = Field(
        default=64,
        ge=1,
        le=256,
    )
    generator: Literal["mamba", "codegen"] = "mamba"

    model_config = {"extra": "forbid"}


class SourceReference(BaseModel):
    rank: int
    chunk_id: str
    repo: str
    path: str
    start_line: int
    end_line: int
    symbol: str | None
    commit_sha: str
    source_url: str


class GenerateResponse(BaseModel):
    answer: str
    model: str

    sources: list[SourceReference]

    retrieval_timing_ms: dict[str, float]

    generation_latency_ms: float
    output_tokens: int
    tokens_per_second: float


# --------------------------------------------------
# Model startup and shutdown
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_project_env()
    if _model_load_enabled():
        threading.Thread(
            target=_load_model_background,
            name="generator-load",
            daemon=True,
        ).start()
    else:
        print("LOAD_MODEL is off. /ask retrieves without generation.")

    yield

    with generation_lock:
        generators.clear()

    print("Inference server stopped.")


def _pick_generator(name: str | None = None):
    key = (name or os.getenv("DEFAULT_GENERATOR", "mamba")).strip().lower()
    with generation_lock:
        if key in generators:
            return generators[key]
        if generators:
            # Fall back to any loaded model so /ask still works mid-load.
            return next(iter(generators.values()))
    return None


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="CDS Mamba-3 RAG Inference Service",
    description=(
        "Model-serving API for Mamba-3 with "
        "ranked CDS retrieval context."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS if "*" not in CORS_ORIGINS else ["*"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():
    ready = bool(generators)
    if ready:
        status = "ready"
    elif model_errors and not model_loading:
        status = "error"
    elif model_loading:
        status = "loading"
    else:
        status = "retrieval_only"
    return {
        "status": status,
        "model": MODEL_NAME if "mamba" in generators else None,
        "backend": MODEL_BACKEND,
        "generation": ready,
        "generators": {
            key: {"label": gen.label, "model_id": gen.model_id, "kind": gen.kind}
            for key, gen in generators.items()
        },
        "generator_errors": dict(model_errors),
        "demo_repos": resolve_repos(None),
        "error": "; ".join(f"{k}: {v}" for k, v in model_errors.items()) or None,
    }


# --------------------------------------------------
# Demo generate (raw prompt, no RAG — prefer /ask for product)
# --------------------------------------------------

class DemoGenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(default=96, ge=1, le=256)
    generator: Literal["mamba", "codegen"] = "mamba"

    model_config = {"extra": "forbid"}


class DemoGenerateResponse(BaseModel):
    answer: str
    model: str
    generation_latency_ms: float
    output_tokens: int
    tokens_per_second: float


@app.post("/generate_demo", response_model=DemoGenerateResponse)
def generate_demo(request: DemoGenerateRequest):
    """Plain completion (no RAG). Prefer /ask for the product demo."""

    gen = _pick_generator(request.generator)
    if gen is None:
        raise HTTPException(status_code=503, detail="No generator is ready yet.")
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    with generation_lock:
        try:
            out = generate_text(
                gen,
                request.prompt,
                max_new_tokens=request.max_new_tokens,
                harness=False,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return DemoGenerateResponse(**out)


# --------------------------------------------------
# Generate endpoint
# --------------------------------------------------

@app.post(
    "/generate",
    response_model=GenerateResponse,
)
def generate(request: GenerateRequest):
    gen = _pick_generator(request.generator)
    if gen is None:
        raise HTTPException(
            status_code=503,
            detail="No generator is ready yet.",
        )

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    if not request.results:
        raise HTTPException(
            status_code=400,
            detail="No retrieved results were provided.",
        )

    ranks = [result.rank for result in request.results]
    expected_ranks = list(range(1, len(ranks) + 1))
    if ranks != expected_ranks:
        raise HTTPException(
            status_code=400,
            detail=(
                "Retrieval results must be ranked "
                "consecutively starting at 1."
            ),
        )

    results = [result.model_dump() for result in request.results]
    prompt = build_rag_prompt(question=request.question, results=results)
    sources = extract_sources(results)

    with generation_lock:
        try:
            out = generate_text(
                gen,
                prompt,
                max_new_tokens=request.max_new_tokens,
                harness=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return GenerateResponse(
            answer=out["answer"],
            model=out["model"],
            sources=sources,
            retrieval_timing_ms=request.timing_ms.model_dump(),
            generation_latency_ms=out["generation_latency_ms"],
            output_tokens=out["output_tokens"],
            tokens_per_second=out["tokens_per_second"],
        )


# --------------------------------------------------
# Ask: retrieve (repo filter) → RAG prompt → generate
# --------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(default=3, ge=1, le=30)
    repos: list[str] | None = None
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    generator: Literal["mamba", "codegen"] = "mamba"
    collapse_gate: bool = True

    model_config = {"extra": "forbid"}


class AskSource(BaseModel):
    rank: int
    chunk_id: str
    repo: str
    path: str
    start_line: int
    end_line: int
    symbol: str | None = None
    commit_sha: str
    source_url: str
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    generation_status: Literal[
        "generated",
        "model_not_ready",
        "no_results",
        "generation_error",
        "collapsed",
    ]
    model: str | None = None
    sources: list[AskSource]
    repos: list[str]
    retrieval_timing_ms: dict[str, float]
    generation_latency_ms: float | None = None
    output_tokens: int | None = None
    tokens_per_second: float | None = None
    detail: str | None = None
    raw_answer: str | None = None


def _generate_from_retrieval(
    question: str,
    results: list[dict],
    timing_ms: dict,
    max_new_tokens: int,
    generator: str,
):
    """Run the RAG /generate path. Retry once with fewer chunks if the prompt is too long."""
    request = GenerateRequest(
        question=question,
        results=results,
        timing_ms=timing_ms,
        max_new_tokens=max_new_tokens,
        generator=generator,  # type: ignore[arg-type]
    )
    try:
        return generate(request)
    except HTTPException as exc:
        if exc.status_code == 400 and "context" in str(exc.detail).lower() and len(results) > 2:
            shorter = GenerateRequest(
                question=question,
                results=results[:2],
                timing_ms=timing_ms,
                max_new_tokens=max_new_tokens,
                generator=generator,  # type: ignore[arg-type]
            )
            return generate(shorter)
        raise


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Retrieve from the demo repos, build the RAG prompt, and generate when a model is loaded."""
    load_project_env()
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        repos = resolve_repos(request.repos)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ready = _pick_generator(request.generator) is not None

    def generate_fn(question: str, results: list[dict], timing_ms: dict) -> dict:
        response = _generate_from_retrieval(
            question,
            results,
            timing_ms,
            request.max_new_tokens,
            request.generator,
        )
        return {
            "answer": response.answer,
            "model": response.model,
            "generation_latency_ms": response.generation_latency_ms,
            "output_tokens": response.output_tokens,
            "tokens_per_second": response.tokens_per_second,
        }

    try:
        payload = run_ask(
            request.question,
            k=request.k,
            repos=repos,
            generate_fn=generate_fn if ready else None,
            collapse_gate=request.collapse_gate,
        )
    except Exception as exc:
        print(f"Retrieval failed: {public_error(exc)}")
        raise HTTPException(status_code=502, detail="Retrieval failed. Check DATABASE_URL and the repo filter.") from exc
    return payload
