from mcp_project.bug_context import extract_context


def test_extract_context_drops_stopwords_and_filler_words():
    result = extract_context("Why is the checkout API failing?")

    assert result["identified_keywords"] == ["checkout", "api"]


def test_extract_context_guesses_endpoint_from_api_mention():
    result = extract_context("Why is the checkout API failing?")

    assert result["possible_endpoints"] == ["/checkout"]


def test_extract_context_uses_explicit_path_in_description():
    result = extract_context("POST /checkout/submit is returning 500 errors")

    assert "/checkout/submit" in result["possible_endpoints"]


def test_extract_context_uses_explicit_endpoint_argument_first():
    result = extract_context("checkout is broken", endpoint="/api/checkout")

    assert result["possible_endpoints"][0] == "/api/checkout"


def test_extract_context_excludes_generic_tech_words_from_components():
    result = extract_context("The payment API and order service are failing")

    assert "api" not in result["possible_components"]
    assert "service" not in result["possible_components"]
    assert "payment" in result["possible_components"]
    assert "order" in result["possible_components"]


def test_extract_context_carries_through_error_message():
    result = extract_context("checkout is broken", error_message="500 Internal Server Error")

    assert result["error_message"] == "500 Internal Server Error"


def test_extract_context_handles_vague_description_gracefully():
    result = extract_context("Why is this not working?")

    assert result["identified_keywords"] == []
    assert result["possible_endpoints"] == []
    assert result["possible_components"] == []
