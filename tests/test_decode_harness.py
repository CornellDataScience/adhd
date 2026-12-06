from inference.decode_harness import looks_collapsed, postprocess, truncate_loops, wrap_prompt


def test_truncate_loops_cuts_repeated_phrase():
    text = "Cornell Data Science is a new initiative that aims " * 3
    cut = truncate_loops(text, ngram=8)
    assert cut.count("Cornell Data Science is a new initiative") == 1


def test_truncate_loops_cuts_repeated_line():
    line = "def load_model(model_id, backend=\"auto\"):"
    assert truncate_loops(f"{line}\n{line}\n{line}", ngram=8) == line


def test_looks_collapsed_on_prompt_echo():
    prompt = "def load_model(model_id, backend=\"auto\"):"
    text = "\n".join([prompt] * 4)
    assert looks_collapsed(text, prompt)


def test_postprocess_strips_leading_prompt_echo():
    prompt = "Hello world"
    assert postprocess("Hello world more text", prompt) == "more text"


def test_wrap_prompt_inserts_body():
    out = wrap_prompt("def f():", enabled=True)
    assert "def f():" in out
    assert "Do not repeat" in out
