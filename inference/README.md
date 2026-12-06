# inference

`/ask` retrieves with a repo filter, builds the RAG prompt, and calls `/generate` when Mamba-3 is loaded. `/generate` is the model call (question + ranked chunks). `/generate_demo` is raw completion with no retrieval.

**Serve on the Runpod CPT pod** (see `docs/INFERENCE_POD_HANDOFF.md`). Do not load models on a laptop.

```bash
# On the pod:
export MODEL_NAME=/workspace/ckpts/cpt/last
export MODEL_BACKEND=torch
export DATABASE_URL=...
bash /workspace/repo/scripts/start_infer_rag.sh
```

`LOAD_MODEL` defaults on only when CUDA is available. `ASK_REPOS` is a comma-separated repo filter; never call `retrieve()` without a repo filter on the full table. `CORS_ORIGINS` widens browser access for the Andy UI.

## Raw CPT server (no RAG)

```bash
MODEL_NAME=/path/to/ckpts/cpt/last MODEL_BACKEND=torch \
  uv run uvicorn inference.raw_server:app --host 0.0.0.0 --port 8000
```

Default decode harness: sampling (`top_k=40`, `top_p=0.9`, `temperature=0.8`),
`repetition_penalty=1.15`, prompt wrap, loop truncate, and up to 2 retries on collapse.
Pass `"raw": true` for greedy no-harness decode.
