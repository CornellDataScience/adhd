import pytest

from inference.ask import DEMO_REPOS, resolve_repos, run_ask
from inference.retrieve_hygiene import pool_size

TIMING = {"embed": 1.0, "search": 2.0, "rerank": 3.0}


def _result(rank: int = 1) -> dict:
    return {
        "rank": rank,
        "score": 0.91,
        "chunk": {
            "id": f"chunk-{rank}",
            "repo": "CornellDataScience/adhd",
            "path": "mamba3/__init__.py",
            "start_line": 30,
            "end_line": 47,
            "symbol": "load_model",
            "language": "python",
            "kind": "code",
            "commit_sha": "a" * 40,
            "source_url": "https://github.com/CornellDataScience/adhd/blob/main/mamba3/__init__.py#L30-L47",
            "file_hash": "b" * 64,
            "token_count": 40,
            "text": "# CornellDataScience/adhd mamba3/__init__.py:30-47 load_model\ndef load_model():\n    return 'torch'",
        },
    }


def test_resolve_repos_rejects_empty_list():
    with pytest.raises(ValueError, match="repos must name"):
        resolve_repos([])


def test_resolve_repos_uses_ask_repos_env(monkeypatch):
    monkeypatch.setenv("ASK_REPOS", "CornellDataScience/adhd, CornellDataScience/FTM-Snake")
    assert resolve_repos(None) == [
        "CornellDataScience/adhd",
        "CornellDataScience/FTM-Snake",
    ]


def test_run_ask_passes_demo_repos_and_skips_generation_without_a_model():
    seen = {}

    def retrieve_fn(question, k=4, repos=None, **kwargs):
        seen["question"] = question
        seen["k"] = k
        seen["repos"] = repos
        return {"question": question, "results": [_result()], "timing_ms": TIMING}

    out = run_ask("How does load_model pick a backend?", k=5, retrieve_fn=retrieve_fn)

    assert seen["repos"] == DEMO_REPOS
    assert seen["k"] == pool_size(5)
    assert None not in seen["repos"]
    assert out["generation_status"] == "model_not_ready"
    assert out["model"] is None
    assert out["sources"][0]["path"] == "mamba3/__init__.py"
    assert out["sources"][0]["rank"] == 1
    assert "load_model" in out["sources"][0]["excerpt"]
    assert out["retrieval_timing_ms"] == TIMING


def test_run_ask_generates_from_retrieved_results():
    seen = {}

    def retrieve_fn(question, k=4, repos=None, **kwargs):
        return {"question": question, "results": [_result(), _result(2)], "timing_ms": TIMING}

    def generate_fn(question, results, timing_ms):
        seen["question"] = question
        seen["ranks"] = [item["rank"] for item in results]
        seen["timing"] = timing_ms
        return {
            "answer": "load_model uses the torch backend [1].",
            "model": "siso-443m",
            "generation_latency_ms": 12.5,
            "output_tokens": 8,
            "tokens_per_second": 20.0,
        }

    out = run_ask(
        "How does load_model pick a backend?",
        repos=["CornellDataScience/adhd"],
        retrieve_fn=retrieve_fn,
        generate_fn=generate_fn,
    )

    assert seen["ranks"] == [1, 2]
    assert seen["timing"] == TIMING
    assert out["generation_status"] == "generated"
    assert out["answer"].startswith("load_model uses the torch backend")
    assert out["model"] == "siso-443m"
    assert out["output_tokens"] == 8
    assert out["repos"] == ["CornellDataScience/adhd"]
    assert len(out["sources"]) == 2


def test_run_ask_keeps_sources_when_generation_fails():
    def retrieve_fn(question, k=4, repos=None, **kwargs):
        return {"question": question, "results": [_result()], "timing_ms": TIMING}

    def generate_fn(question, results, timing_ms):
        raise RuntimeError("context window exceeded")

    out = run_ask("How does load_model work?", repos=["CornellDataScience/adhd"], retrieve_fn=retrieve_fn, generate_fn=generate_fn)

    assert out["generation_status"] == "generation_error"
    assert out["sources"][0]["chunk_id"] == "chunk-1"
    assert "context window" in out["detail"]
    assert "Found 1 matching chunk" in out["answer"]


def test_run_ask_with_no_hits_does_not_generate():
    def retrieve_fn(question, k=4, repos=None, **kwargs):
        return {"question": question, "results": [], "timing_ms": TIMING}

    def generate_fn(question, results, timing_ms):
        raise AssertionError("generate should not run without hits")

    out = run_ask("unrelated", repos=["CornellDataScience/adhd"], retrieve_fn=retrieve_fn, generate_fn=generate_fn)

    assert out["generation_status"] == "no_results"
    assert out["sources"] == []


def test_run_ask_abstains_when_rerank_scores_are_near_zero():
    weak = _result()
    weak["score"] = 0.0

    def retrieve_fn(question, k=4, repos=None, **kwargs):
        return {"question": question, "results": [weak], "timing_ms": TIMING}

    def generate_fn(question, results, timing_ms):
        raise AssertionError("generate should not run on weak retrieval")

    out = run_ask(
        "Who is the president of France?",
        repos=["CornellDataScience/adhd"],
        retrieve_fn=retrieve_fn,
        generate_fn=generate_fn,
    )

    assert out["generation_status"] == "no_results"
    assert "do not know" in out["answer"].lower()
    assert out["sources"][0]["chunk_id"] == "chunk-1"


def test_run_ask_returns_sources_only_when_generation_collapses():
    def retrieve_fn(question, k=4, repos=None, **kwargs):
        return {"question": question, "results": [_result()], "timing_ms": TIMING}

    def generate_fn(question, results, timing_ms):
        loop = "the geometry of the geometry of the geometry of the geometry of the geometry of the geometry "
        return {
            "answer": loop * 4,
            "model": "siso-443m",
            "generation_latency_ms": 9.0,
            "output_tokens": 40,
            "tokens_per_second": 10.0,
        }

    out = run_ask(
        "What is geometry dash?",
        repos=["CornellDataScience/adhd"],
        retrieve_fn=retrieve_fn,
        generate_fn=generate_fn,
    )
    assert out["generation_status"] == "collapsed"
    assert "reliable answer" in out["answer"].lower()
    assert "geometry of the geometry" in out["raw_answer"]
    assert out["sources"][0]["path"] == "mamba3/__init__.py"


def test_run_ask_can_disable_collapse_gate():
    def retrieve_fn(question, k=4, repos=None, **kwargs):
        return {"question": question, "results": [_result()], "timing_ms": TIMING}

    junk = ("the geometry of the geometry of the geometry of the geometry of the geometry of the geometry " * 4)

    def generate_fn(question, results, timing_ms):
        return {
            "answer": junk,
            "model": "siso-443m",
            "generation_latency_ms": 9.0,
            "output_tokens": 40,
            "tokens_per_second": 10.0,
        }

    out = run_ask(
        "What is geometry dash?",
        repos=["CornellDataScience/adhd"],
        retrieve_fn=retrieve_fn,
        generate_fn=generate_fn,
        collapse_gate=False,
    )
    assert out["generation_status"] == "collapsed"
    assert out["answer"] == junk
    assert out["raw_answer"] == junk
    assert "gate off" in (out.get("detail") or "").lower()


def test_ask_route_uses_repo_filter(monkeypatch):
    from inference.prototype_server import AskRequest, ask

    def fake_retrieve(question, k=4, repos=None, **kwargs):
        assert repos == ["CornellDataScience/adhd"]
        assert k == pool_size(3)
        return {"question": question, "results": [_result()], "timing_ms": TIMING}

    monkeypatch.setattr("inference.ask._retrieve", fake_retrieve)
    monkeypatch.setattr("inference.prototype_server._pick_generator", lambda _name=None: None)

    out = ask(AskRequest(question="How does load_model pick a backend?", repos=["CornellDataScience/adhd"]))

    assert out["generation_status"] == "model_not_ready"
    assert out["sources"][0]["repo"] == "CornellDataScience/adhd"


def test_ask_route_generates_when_the_model_is_loaded(monkeypatch):
    from inference.prototype_server import AskRequest, ask

    def fake_retrieve(question, k=4, repos=None, **kwargs):
        assert repos == ["CornellDataScience/adhd"]
        return {"question": question, "results": [_result()], "timing_ms": TIMING}

    def fake_generate(question, results, timing_ms, max_new_tokens, generator):
        assert question.startswith("How does load_model")
        assert results[0]["chunk"]["symbol"] == "load_model"
        assert max_new_tokens == 64
        assert generator == "mamba"

        class Response:
            answer = "load_model uses the torch backend [1]."
            model = "siso-443m"
            generation_latency_ms = 5.0
            output_tokens = 7
            tokens_per_second = 11.0

        return Response()

    monkeypatch.setattr("inference.ask._retrieve", fake_retrieve)
    monkeypatch.setattr("inference.prototype_server._pick_generator", lambda _name=None: object())
    monkeypatch.setattr("inference.prototype_server._generate_from_retrieval", fake_generate)

    out = ask(AskRequest(question="How does load_model pick a backend?", repos=["CornellDataScience/adhd"]))

    assert out["generation_status"] == "generated"
    assert out["answer"] == "load_model uses the torch backend [1]."
    assert out["model"] == "siso-443m"
    assert out["sources"][0]["source_url"].startswith("https://github.com/")


def test_ask_route_rejects_blank_question():
    from fastapi import HTTPException

    from inference.prototype_server import AskRequest, ask

    with pytest.raises(HTTPException) as caught:
        ask(AskRequest(question="  "))
    assert caught.value.status_code == 400
