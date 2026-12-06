# RAG ask quality: before vs after (hygiene + short context + collapse gate)

Snapshot: **2026-12-06**. Pod `tt61jtc8v2dksq`. Same five questions.

**Before:** decode harness + low-score abstain only (no hygiene / truncate / collapse gate).

**After:** (1) retrieve hygiene, (2) truncated RAG chunks + `k=3`, (3) collapse → sources-only.

## Summary

| # | Question | Before status | After status | What improved |
|---|---|---|---|---|
| q1 | How does load_model pick a backend? | `generated` | `collapsed` | Schema JSON demoted; `mamba3/__init__.py` rises. Collapse gate catches repeated junk when it appears. |
| q2 | What is the geometry dash RL project trying to learn? | `generated` | `collapsed` | Dropped `pyproject.toml`; prefers README/checkpoint. Collapsed junk → sources-only. |
| q3 | How does adaptive cache decide what to evict? | `generated` | `collapsed` | Still code/tests. Collapsed junk → sources-only instead of wrong prose. |
| q4 | Who is the current President of France? | `no_results` | `no_results` | Abstain unchanged (correct). |
| q5 | Where is retrieve() implemented and what happens when repos is None? | `generated` | `collapsed` | `STATUS.md` gone; only `retrieve.py`. Collapsed junk → sources-only. |

## q1. How does load_model pick a backend?

### Before

- **status:** `generated`
- **sources:**
  - [1] contracts/retrieve.schema.json:66 (None)
  - [2] README.md:29 (adhd > Two backends, one interface)
  - [3] mamba3/__init__.py:19 (official_kernels_available, load_model)
  - [4] contracts/retrieve.schema.json:30 (None)

```
Try to check how many other users have loaded models before yours;
if they don't match it well enough, consider adding more parameters like this
or change your own
onders, but remember there's no need to modify these too much;
this will affect performance at worst; make sure everything works correctly by itself.
 If
```

### After

- **status:** `collapsed`
- **detail:** generator output looked collapsed; returning sources only
- **sources:**
  - [1] README.md:29 (adhd > Two backends, one interface)
  - [2] mamba3/__init__.py:19 (official_kernels_available, load_model)
  - [3] inference/demo_rag.py:43 (main)

```
The generator did not produce a reliable answer. See the 3 retrieved sources below.
```

## q2. What is the geometry dash RL project trying to learn?

### Before

- **status:** `generated`
- **sources:**
  - [1] checkpoint1.md:1 (GD RL Checkpoint 1 — BC + PPO Pipeline State, GD RL Checkpoint 1 — BC + PPO Pipeline State > Project Overview, GD RL Checkpoint 1 — BC + PPO Pipeline State > Project Overview > Stack)
  - [2] pyproject.toml:1 (None)
  - [3] README.md:1 (geometry-dash-rl, geometry-dash-rl > Requirements, geometry-dash-rl > Setup, geometry-dash-rl > Repository layout)
  - [4] src/README.md:1 (src/, src/ > Packages)

```
For this iteration we'll train on two classes of agents,
class_teachers and class_learners
and run them both through each of these configurations¶
class_Teachers will be able to infer more features than students —
but teachers should make better decisions about which feature subset they use
for their own inference needs (
```

### After

- **status:** `collapsed`
- **detail:** generator output looked collapsed; returning sources only
- **sources:**
  - [1] checkpoint1.md:1 (GD RL Checkpoint 1 — BC + PPO Pipeline State, GD RL Checkpoint 1 — BC + PPO Pipeline State > Project Overview, GD RL Checkpoint 1 — BC + PPO Pipeline State > Project Overview > Stack)
  - [2] README.md:1 (geometry-dash-rl, geometry-dash-rl > Requirements, geometry-dash-rl > Setup, geometry-dash-rl > Repository layout)
  - [3] src/README.md:1 (src/, src/ > Packages)

```
The generator did not produce a reliable answer. See the 3 retrieved sources below.
```

## q3. How does adaptive cache decide what to evict?

### Before

- **status:** `generated`
- **sources:**
  - [1] src/core/cache.rs:33 (Cache<P, MM_SIZE>.access)
  - [2] tests/cache_test.rs:268 (lru_no_eviction_below_capacity, lru_without_hits_evicts_oldest)
  - [3] src/policies/optimal.rs:70 (tests)
  - [4] tests/cache_test.rs:294 (lru_hit_protects_key_from_eviction, lru_eviction_sequence_tracks_recency)

```
Adaptive caching chooses which entries it will get back based on their location and how many of them exist in memory, while still keeping track of each client's position relative to other clients that may have come before them so they can help prevent others from being deleted.[1 ]
If all but two matches with your client remain after the
```

### After

- **status:** `collapsed`
- **detail:** generator output looked collapsed; returning sources only
- **sources:**
  - [1] src/core/cache.rs:33 (Cache<P, MM_SIZE>.access)
  - [2] tests/cache_test.rs:268 (lru_no_eviction_below_capacity, lru_without_hits_evicts_oldest)
  - [3] tests/cache_test.rs:294 (lru_hit_protects_key_from_eviction, lru_eviction_sequence_tracks_recency)

```
The generator did not produce a reliable answer. See the 3 retrieved sources below.
```

## q4. Who is the current President of France?

### Before

- **status:** `no_results`
- **detail:** top_score=0.0004 below MIN_RERANK_SCORE=0.15
- **sources:**
  - [1] contracts/chunk.schema.json:20 (None)
  - [2] retrieval/README.md:21 (Retrieval > v0 — BM25 and a code tokenizer (implemented))
  - [3] STATUS.md:1 (Pipeline status, Pipeline status > Changelog)

```
I do not know from the indexed repository context. Try a more specific question about one of the demo projects.
```

### After

- **status:** `no_results`
- **detail:** top_score=0.0001 below MIN_RERANK_SCORE=0.15
- **sources:**
  - [1] retrieval/README.md:21 (Retrieval > v0 — BM25 and a code tokenizer (implemented))
  - [2] retrieval/README.md:1 (Retrieval)
  - [3] inference/README.md:1 (inference)

```
I do not know from the indexed repository context. Try a more specific question about one of the demo projects.
```

## q5. Where is retrieve() implemented and what happens when repos is None?

### Before

- **status:** `generated`
- **sources:**
  - [1] retrieval/retrieve.py:38 (retrieve)
  - [2] retrieval/retrieve.py:60 (retrieve, _load_chunks)
  - [3] retrieval/README.md:7 (Retrieval > Interface)
  - [4] retrieval/retrieve.py:95 (_connect, _fetch_chunks, _public_chunk)

```
# CornellDataScience /undeeply/03/02
# CornellDataScience adhd retrievals -- by _public_chunk he would become king because his father died while reigning over Israelites during their exile on other lands.
There were many different kings who ruled after David but there wasn’t much continuity among them
```

### After

- **status:** `collapsed`
- **detail:** generator output looked collapsed; returning sources only
- **sources:**
  - [1] retrieval/retrieve.py:38 (retrieve)
  - [2] retrieval/retrieve.py:60 (retrieve, _load_chunks)
  - [3] retrieval/retrieve.py:95 (_connect, _fetch_chunks, _public_chunk)

```
The generator did not produce a reliable answer. See the 3 retrieved sources below.
```

## Takeaway

- Retrieval is clearer: fewer schema/config distractors; symbol/path boost helps.
- Collapse gate stops shipping looping CPT text for several questions; UI shows sources instead.
- Off-topic abstain still works.
- Faithful short answers still need a better generator (SFT / stronger model); CPT alone is not enough.
