import pytest
import tiktoken

from cortex.engine.token_budgeter import ENCODING_NAME, HARD_TOKEN_CEILING, TokenBudgeter

ENC = tiktoken.get_encoding(ENCODING_NAME)


def _count_tokens(text: str) -> int:
    return len(ENC.encode(text, disallowed_special=()))


def test_token_budget_packing():
    budgeter = TokenBudgeter(max_tokens=100)
    items = [
        {"section": "Arch", "content": "Short text 1"},
        {"section": "Arch", "content": "Short text 2"},
        {"section": "Arch", "content": "A" * 2000},  # should be trimmed to fit
    ]
    packed = budgeter.pack(items)
    assert _count_tokens(packed) <= 100
    assert "Short text 1" in packed
    assert "Short text 2" in packed
    assert "A" * 2000 not in packed
    assert "### Arch\nA" in packed


def test_token_budget_empty_items():
    budgeter = TokenBudgeter(max_tokens=500)
    packed = budgeter.pack([])
    assert packed == ""
    assert _count_tokens(packed) == 0


def test_token_budget_default_section():
    budgeter = TokenBudgeter(max_tokens=500)
    items = [
        {"content": "Missing section"},
        {"section": "", "content": "Empty section"},
        {"section": "   ", "content": "Whitespace section"},
    ]
    packed = budgeter.pack(items)
    assert packed.count("### Context\n") == 3
    assert "Missing section" in packed
    assert "Empty section" in packed
    assert "Whitespace section" in packed
    assert _count_tokens(packed) <= 500


def test_token_budget_estimate_tokens():
    budgeter = TokenBudgeter(max_tokens=1000)
    assert budgeter.estimate_tokens("") == 0
    for sample in [
        "abc",
        "abcd",
        "abcdefgh",
        "a" * 400,
        "### Arch\n🚀漢語 café\n",
        "literal <|endoftext|> marker",
    ]:
        assert budgeter.estimate_tokens(sample) == _count_tokens(sample)


@pytest.mark.parametrize("bad_budget", [0, -1, -100, False, True, 1.5])
def test_token_budget_validates_positive_max_tokens(bad_budget):
    with pytest.raises(ValueError, match="positive integer"):
        TokenBudgeter(max_tokens=bad_budget)


def test_rendered_context_obeys_hard_cap():
    budgeter = TokenBudgeter(max_tokens=10_000)
    assert budgeter.max_tokens == HARD_TOKEN_CEILING == 2500

    dense_chunk = "🚀🔥✨漢語記憶系統café naïve résumé "
    items = [
        {"section": f"Section {i}", "content": dense_chunk * 200}
        for i in range(5)
    ]
    packed = budgeter.pack(items)

    assert packed
    assert "\ufffd" not in packed
    assert _count_tokens(packed) <= 2500


@pytest.mark.parametrize(
    "content",
    [
        "🚀" * 20,
        "漢語記憶系統" * 10,
        "café naïve résumé " * 10,
        "mix 🚀 漢 café <|endoftext|> end " * 5,
    ],
)
def test_token_budget_trims_dense_unicode_without_replacement_artifacts(content):
    for budget in range(1, 26):
        budgeter = TokenBudgeter(max_tokens=budget)
        packed = budgeter.pack([{"section": "Unicode", "content": content}])
        assert _count_tokens(packed) <= budget
        assert "\ufffd" not in packed
        if packed:
            prefix = "### Unicode\n"
            assert packed.startswith(prefix)
            assert packed.endswith("\n")
            trimmed_body = packed[len(prefix) : -1]
            assert trimmed_body
            assert content.startswith(trimmed_body)


def test_token_budget_tiny_budgets_and_headings():
    items = [{"section": "Architecture", "content": "Always validate boundaries."}]
    header_plus_one = "### Architecture\nA\n"
    min_with_content = _count_tokens(header_plus_one)

    for budget in range(1, min_with_content):
        packed = TokenBudgeter(max_tokens=budget).pack(items)
        assert packed == ""
        assert _count_tokens(packed) <= budget

    exact_budget = TokenBudgeter(max_tokens=min_with_content)
    packed = exact_budget.pack(items)
    assert packed == "### Architecture\nAlways\n"
    assert _count_tokens(packed) == min_with_content

    long_heading_item = [{"section": "VeryLongHeading " * 50, "content": "short"}]
    assert TokenBudgeter(max_tokens=10).pack(long_heading_item) == ""


def test_token_budget_counts_headings_and_separators():
    items = [
        {"section": "First Heading", "content": "alpha beta gamma"},
        {"section": "Second Heading", "content": "delta epsilon zeta"},
    ]
    full_rendered = (
        "### First Heading\nalpha beta gamma\n"
        "\n"
        "### Second Heading\ndelta epsilon zeta\n"
    )
    exact_tokens = _count_tokens(full_rendered)

    assert TokenBudgeter(max_tokens=exact_tokens).pack(items) == full_rendered

    one_less = TokenBudgeter(max_tokens=exact_tokens - 1).pack(items)
    assert one_less != full_rendered
    assert _count_tokens(one_less) <= exact_tokens - 1
    assert "### First Heading\nalpha beta gamma\n" in one_less


def test_token_budget_preserves_section_priority_on_trim():
    budgeter = TokenBudgeter(max_tokens=25)
    items = [
        {"section": "One", "content": "first"},
        {"section": "Two", "content": "word " * 100},
        {"section": "Three", "content": "should not jump ahead"},
    ]
    packed = budgeter.pack(items)
    assert _count_tokens(packed) <= 25
    assert "### One\nfirst\n" in packed
    assert "### Two\n" in packed
    assert "### Three" not in packed


def test_token_budget_handles_empty_content_item():
    empty_item = [{"section": "HeaderOnly", "content": "   "}]
    expected = "### HeaderOnly\n\n"
    needed = _count_tokens(expected)

    assert TokenBudgeter(max_tokens=needed).pack(empty_item) == expected
    assert TokenBudgeter(max_tokens=needed - 1).pack(empty_item) == ""
