from inference.retrieve_hygiene import pool_size, sanitize_results


def _hit(path: str, *, kind: str = "code", symbol: str | None = None, score: float = 0.99, rank: int = 1):
    return {
        "rank": rank,
        "score": score,
        "chunk": {
            "id": path,
            "repo": "CornellDataScience/adhd",
            "path": path,
            "start_line": 1,
            "end_line": 10,
            "symbol": symbol,
            "language": "python",
            "kind": kind,
            "commit_sha": "a" * 40,
            "source_url": "https://example.com",
            "file_hash": "b" * 64,
            "token_count": 20,
            "text": f"# {path}\nbody",
        },
    }


def test_pool_size_fetches_extra_candidates():
    assert pool_size(3) >= 9
    assert pool_size(3) <= 20


def test_sanitize_prefers_code_with_matching_symbol_over_schema():
    results = [
        _hit("contracts/retrieve.schema.json", kind="doc", score=1.0, rank=1),
        _hit("mamba3/__init__.py", kind="code", symbol="load_model", score=0.99, rank=2),
        _hit("README.md", kind="readme", score=0.98, rank=3),
    ]
    cleaned = sanitize_results("How does load_model pick a backend?", results, k=2)
    assert cleaned[0]["chunk"]["path"] == "mamba3/__init__.py"
    assert cleaned[0]["rank"] == 1
    assert cleaned[1]["rank"] == 2
    assert all(item["chunk"]["path"].endswith(".schema.json") is False for item in cleaned)


def test_sanitize_keeps_k_and_rewrites_ranks():
    results = [_hit(f"a/{i}.py", rank=i + 1, score=0.9 - i * 0.01) for i in range(5)]
    cleaned = sanitize_results("cache eviction", results, k=3)
    assert [item["rank"] for item in cleaned] == [1, 2, 3]
