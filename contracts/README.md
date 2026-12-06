# contracts

JSON Schemas that every part of the pipeline codes against. Change them in their own PR.

- `chunk.schema.json`: one line of `chunks.jsonl` / one row of the `chunks` table. The row's `embedding` and `embedding_model` columns are not part of this object.
- `retrieve.schema.json`: `/retrieve` request and response. `score` is the reranker's probability of yes. `rank` 1 is the citation `[1]`.
- `generate.schema.json`: `/generate` request and response (same for Mamba-3 and the Transformer)
- `examples.json`: one made-up question followed through embedding, ranking, reranking, and the retrieve response. The numbers show the shape. They are not a measured run.

`retrieve()` returns only `retrieve_response`. The embedding and the rank lists stay inside the pipeline.

## Embedding

`index/embed.py` writes this onto the chunk row. The vector has 1024 values and L2 norm 1. The question vector is computed at query time and is not stored. Chunk text is embedded as stored. The question is wrapped as `Instruct: {task}\nQuery:{question}` with no space after `Query:`.

## Ranking

BM25 and cosine each produce an id list, best first, at most 50. A chunk with a null embedding can appear in the BM25 list only. Reciprocal rank fusion then scores `1 / (60 + rank)` on each list and adds the two terms. In the example the README chunk leads fusion because it is rank 1 on BM25 and rank 2 on cosine (`1/61 + 1/62`). `load_model` is rank 3 on BM25 and rank 1 on cosine (`1/63 + 1/61`).

## Reranking

`Qwen/Qwen3-Reranker-0.6B` scores the fused hits in that order. Each value is the probability of yes. Sorting those probabilities puts `load_model` first, ahead of the chunk fusion had ranked first.

## Retrieve response

The same two chunks, best first, with the reranker probabilities as `score`. The third fused hit is dropped because `k` is 2. `timing_ms.embed` is the query embedding, `timing_ms.search` is the two lists plus the merge, and `timing_ms.rerank` is the rescore.
