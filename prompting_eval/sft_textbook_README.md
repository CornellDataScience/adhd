# CDS explanation textbook (SFT data)

The 2026-12-03 crawler pass cloned 119/119 public repos under
`CornellDataScience` (`data/repos/manifest.json`) and chunked them into
`data/chunks.jsonl` (219,682 chunks; `data/` is gitignored).

`data/chunks.jsonl` was then sampled and written up into two machine-checked
files:

- `sft_textbook_train.jsonl` — **124** train rows
- `sft_textbook_eval.jsonl` — **30** held-out rows

Total: **154** rows. Every row validated with `json.loads`, `build_prompt`,
and `mamba3.train.sft.load_examples`. Each row has
`{"question", "retrieve_response": {...}, "answer"}`. Non-abstention rows have
3–5 grounded sentences and a `[1]` citation; 16 rows are abstentions
(`I don't know. The sources do not contain the answer.`).

The earlier 48-row file generated from docstring extracts is intentionally
not used anymore — it taught format, not understanding.
