# app

Static CDS-inspired frontend for the project assistant. The chat posts to
`POST /ask` on the Runpod CPT inference pod (RAG retrieve → prompt → generate).

## Run the UI

```bash
python3 -m http.server 3000 --directory app
```

Open http://127.0.0.1:3000. The default API base is the Runpod proxy from
`docs/INFERENCE_POD_HANDOFF.md`. Override with `?api=https://...` or
`localStorage.setItem('adhd_api_base', 'https://...')`.

Do **not** run the model server on a laptop. On the pod:

```bash
# see docs/INFERENCE_POD_HANDOFF.md and scripts/start_infer_rag.sh
MODEL_NAME=/workspace/ckpts/cpt/last DATABASE_URL=... \
  bash /workspace/repo/scripts/start_infer_rag.sh
```

`ASK_REPOS` overrides the demo list. Never call `retrieve()` with no repo filter.
