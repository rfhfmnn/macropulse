import pytest

from src.prompts import (
    ARTICLE_END_DELIMITER,
    ARTICLE_START_DELIMITER,
    SYSTEM_PROMPT,
    build_extraction_prompt,
)


def test_system_prompt_is_non_empty_and_covers_core_rules() -> None:
    assert isinstance(SYSTEM_PROMPT, str)
    assert SYSTEM_PROMPT.strip() != ""

    lowered = SYSTEM_PROMPT.lower()
    assert "economic news" in lowered
    assert "boilerplate" in lowered
    assert "navigation" in lowered
    assert "cookie" in lowered
    assert "advertisements" in lowered
    assert "related-article" in lowered
    assert "share buttons" in lowered
    assert "never invent" in lowered
    assert "null" in lowered
    assert "empty list" in lowered
    assert "spanish" in lowered


def test_build_extraction_prompt_strips_outer_whitespace_and_adds_delimiters() -> None:
    raw_text = "  \n\tCentral Bank holds benchmark rate at 5.25%.\n\n  "

    prompt = build_extraction_prompt(raw_text)

    assert isinstance(prompt, str)
    assert ARTICLE_START_DELIMITER in prompt
    assert ARTICLE_END_DELIMITER in prompt

    start_idx = prompt.index(ARTICLE_START_DELIMITER)
    end_idx = prompt.index(ARTICLE_END_DELIMITER)
    assert start_idx > 0
    assert start_idx < end_idx

    wrapped_content = prompt[start_idx + len(ARTICLE_START_DELIMITER) : end_idx]
    assert wrapped_content == "\nCentral Bank holds benchmark rate at 5.25%.\n"


@pytest.mark.parametrize("empty_input", ["", " ", "   ", "\n\t  ", "\r\n\t "])
def test_build_extraction_prompt_raises_value_error_on_empty_or_whitespace(
    empty_input: str,
) -> None:
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        build_extraction_prompt(empty_input)


def test_build_extraction_prompt_preserves_quotes_newlines_and_unicode_symbols() -> None:
    article = (
        'La inflación subió un 3,4% en España —según el INE—.\n'
        '"El euro cotizó a €1,08 frente a $1,00", indicó el analista.\n'
        "¿Habrá recorte de tasas del 0,25% en otoño?"
    )

    prompt = build_extraction_prompt(f"\n  {article}  \n")

    start_idx = prompt.index(ARTICLE_START_DELIMITER) + len(ARTICLE_START_DELIMITER)
    end_idx = prompt.index(ARTICLE_END_DELIMITER)
    extracted_body = prompt[start_idx:end_idx].strip("\n")

    assert extracted_body == article
    assert "€" in prompt
    assert "$" in prompt
    assert "%" in prompt
    assert "inflación" in prompt
    assert "España" in prompt
    assert '"El euro cotizó a €1,08 frente a $1,00"' in prompt
