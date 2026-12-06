
from inference.rag_prompt import (
    MAX_CHUNK_CHARS,
    build_rag_prompt,
    extract_sources,
)


def test_retrieval_to_prompt():
    results = [
        {
            "rank": 1,
            "score": 0.91,
            "chunk": {
                "id": "test-chunk-1",
                "repo": "CornellDataScience/adhd",
                "path": "mamba3/__init__.py",
                "start_line": 30,
                "end_line": 47,
                "symbol": "load_model",
                "commit_sha": "a" * 40,
                "source_url": (
                    "https://github.com/CornellDataScience/adhd/"
                    "blob/main/mamba3/__init__.py"
                ),
                "text": "load_model chooses a model backend.",
            },
        }
    ]

    prompt = build_rag_prompt(
        "How does load_model work?",
        results,
    )

    sources = extract_sources(results)

    assert "[1]" in prompt
    assert "load_model chooses a model backend." in prompt
    assert "Do not repeat yourself" in prompt
    assert "cite sources as [1]" in prompt

    assert len(sources) == 1
    assert sources[0]["rank"] == 1
    assert sources[0]["path"] == "mamba3/__init__.py"
    assert sources[0]["chunk_id"] == "test-chunk-1"
    assert sources[0]["symbol"] == "load_model"
    assert sources[0]["commit_sha"] == "a" * 40


def test_build_rag_prompt_truncates_long_chunks():
    long_body = "x" * (MAX_CHUNK_CHARS + 200)
    results = [
        {
            "rank": 1,
            "score": 0.9,
            "chunk": {
                "id": "long",
                "repo": "CornellDataScience/adhd",
                "path": "big.py",
                "start_line": 1,
                "end_line": 99,
                "symbol": None,
                "commit_sha": "a" * 40,
                "source_url": "https://example.com",
                "text": f"# header\n{long_body}",
            },
        }
    ]
    prompt = build_rag_prompt("q", results)
    assert "# header" in prompt
    assert long_body not in prompt
    assert "…" in prompt
