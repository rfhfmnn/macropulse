from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from dotenv import load_dotenv as real_load_dotenv

from src import extractor
from src.extractor import DEFAULT_MODEL, create_client, generate_text


def test_default_model_is_gemini_3_8_flash() -> None:
    assert DEFAULT_MODEL == "gemini-3.8-flash"


def test_create_client_reads_api_key_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "  env-test-key  ")
    mock_load_dotenv = MagicMock(return_value=False)
    mock_client_instance = MagicMock()
    mock_client_cls = MagicMock(return_value=mock_client_instance)

    monkeypatch.setattr(extractor, "load_dotenv", mock_load_dotenv)
    monkeypatch.setattr(extractor.genai, "Client", mock_client_cls)

    client = create_client()

    assert client is mock_client_instance
    mock_load_dotenv.assert_called_once_with()
    mock_client_cls.assert_called_once_with(api_key="env-test-key")


def test_create_client_loads_api_key_from_dotenv_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("GEMINI_API_KEY=dotenv-test-key\n", encoding="utf-8")

    # Ensure monkeypatch restores GEMINI_API_KEY state after load_dotenv mutates os.environ.
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(
        extractor,
        "load_dotenv",
        lambda: real_load_dotenv(dotenv_path=dotenv_file),
    )

    mock_client_instance = MagicMock()
    mock_client_cls = MagicMock(return_value=mock_client_instance)
    monkeypatch.setattr(extractor.genai, "Client", mock_client_cls)

    client = create_client()

    assert client is mock_client_instance
    mock_client_cls.assert_called_once_with(api_key="dotenv-test-key")


def test_create_client_uses_explicit_api_key_without_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    mock_load_dotenv = MagicMock(return_value=False)
    mock_client_instance = MagicMock()
    mock_client_cls = MagicMock(return_value=mock_client_instance)

    monkeypatch.setattr(extractor, "load_dotenv", mock_load_dotenv)
    monkeypatch.setattr(extractor.genai, "Client", mock_client_cls)

    client = create_client(api_key="  direct-test-key  ")

    assert client is mock_client_instance
    mock_load_dotenv.assert_not_called()
    mock_client_cls.assert_called_once_with(api_key="direct-test-key")


@pytest.mark.parametrize("bad_env_value", [None, "", " ", "   \t\n"])
def test_create_client_raises_value_error_when_env_key_missing_or_blank(
    bad_env_value: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if bad_env_value is None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_KEY", bad_env_value)

    monkeypatch.setattr(extractor, "load_dotenv", MagicMock(return_value=False))
    mock_client_cls = MagicMock()
    monkeypatch.setattr(extractor.genai, "Client", mock_client_cls)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_client()

    mock_client_cls.assert_not_called()


@pytest.mark.parametrize("bad_explicit_key", ["", " ", "\n\t  "])
def test_create_client_raises_value_error_when_explicit_key_is_blank(
    bad_explicit_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client_cls = MagicMock()
    monkeypatch.setattr(extractor.genai, "Client", mock_client_cls)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_client(api_key=bad_explicit_key)

    mock_client_cls.assert_not_called()


def test_generate_text_calls_interactions_create_with_default_model() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text="Inflation eased to 2.9% in March."
    )

    result = generate_text("  Summarize the inflation report.  ", client=mock_client)

    assert result == "Inflation eased to 2.9% in March."
    mock_client.interactions.create.assert_called_once_with(
        model=DEFAULT_MODEL,
        input="Summarize the inflation report.",
    )


def test_generate_text_supports_custom_model_and_default_client_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text="Rate held at 5.25%."
    )
    mock_create_client = MagicMock(return_value=mock_client)
    monkeypatch.setattr(extractor, "create_client", mock_create_client)

    result = generate_text("Check central bank decision.", model="gemini-4-argon")

    assert result == "Rate held at 5.25%."
    mock_create_client.assert_called_once_with()
    mock_client.interactions.create.assert_called_once_with(
        model="gemini-4-argon",
        input="Check central bank decision.",
    )


@pytest.mark.parametrize("empty_prompt", ["", " ", "   ", "\n\t  ", "\r\n\t "])
def test_generate_text_raises_value_error_on_empty_or_whitespace_prompt(
    empty_prompt: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client = MagicMock()
    mock_create_client = MagicMock()
    monkeypatch.setattr(extractor, "create_client", mock_create_client)

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        generate_text(empty_prompt, client=mock_client)

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        generate_text(empty_prompt)

    mock_client.interactions.create.assert_not_called()
    mock_create_client.assert_not_called()


def test_generate_text_raises_value_error_when_output_text_is_none() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(output_text=None)

    with pytest.raises(ValueError, match="no text output"):
        generate_text("Hello Gemini", client=mock_client)
