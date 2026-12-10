"""Offline unit tests for RSS news ingestion in src/ingest.py."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import ValidationError

from src import ingest as ingest_module
from src.ingest import (
    DEFAULT_INGEST_HOURS,
    DEFAULT_INGEST_OUTPUT_DIR,
    DEFAULT_MAX_ARTICLES,
    DEFAULT_RSS_QUERIES,
    DEFAULT_RSS_QUERY,
    IngestedArticle,
    IngestSummary,
    NewsItem,
    build_google_news_rss_url,
    deduplicate_items,
    fetch_article_content,
    fetch_articles,
    fetch_rss_feeds,
    filter_macroeconomic_items,
    filter_recent_items,
    format_article_txt,
    get_daily_data_dir,
    get_default_rss_urls,
    headline_similarity,
    is_allowed_by_robots,
    is_macroeconomic_item,
    main,
    normalize_url,
    parse_args,
    parse_rss_feed,
    save_ingested_articles,
    slugify_title,
)

SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Economía Córdoba - Google News</title>
    <item>
      <title>La inflación en Córdoba se ubicó en 2,8% en noviembre</title>
      <link>https://example.com/inflacion-cordoba</link>
      <pubDate>Thu, 10 Dec 2026 12:00:00 GMT</pubDate>
      <description>&lt;p&gt;El índice de precios de &lt;b&gt;Córdoba&lt;/b&gt; mostró una leve baja.&lt;/p&gt;</description>
      <source url="https://lavoz.example.com">La Voz del Interior</source>
    </item>
    <item>
      <title>Exportaciones agroindustriales cordobesas crecieron 5%</title>
      <link>https://example.com/exportaciones-cba</link>
      <description>Sin fecha publicada pero con resumen.</description>
    </item>
    <item>
      <title>Entrada sin link</title>
      <description>Debe ser ignorada.</description>
    </item>
    <item>
      <title>Entrada con link inválido</title>
      <link>ftp://invalid.example.com/item</link>
      <description>Debe ser ignorada.</description>
    </item>
  </channel>
</rss>
"""


# ---------------------------------------------------------------------------
# NewsItem validation
# ---------------------------------------------------------------------------


def test_news_item_validates_and_normalizes_fields() -> None:
    naive_dt = datetime(2026, 12, 10, 10, 0, 0)
    item = NewsItem(
        title="  Inflación   en Córdoba  ",
        source="  ",
        published_at=naive_dt,
        summary="<p>Suba de <b>2,8%</b> en alimentos.</p>",
        url="  https://example.com/news/1  ",
    )

    assert item.title == "Inflación en Córdoba"
    assert item.source == "Unknown"
    assert item.published_at == datetime(2026, 12, 10, 10, 0, 0, tzinfo=UTC)
    assert item.summary == "Suba de 2,8% en alimentos."
    assert item.url == "https://example.com/news/1"
    assert item.related_urls == []


@pytest.mark.parametrize("bad_title", ["", "   "])
def test_news_item_rejects_empty_title(bad_title: str) -> None:
    with pytest.raises(ValidationError):
        NewsItem(title=bad_title, url="https://example.com/1")


@pytest.mark.parametrize("bad_url", ["", "not-a-url", "ftp://example.com/file"])
def test_news_item_rejects_invalid_url(bad_url: str) -> None:
    with pytest.raises(ValidationError):
        NewsItem(title="Valid headline", url=bad_url)


# ---------------------------------------------------------------------------
# Google News RSS URL & default feeds
# ---------------------------------------------------------------------------


def test_build_google_news_rss_url_encodes_query_and_locale() -> None:
    url = build_google_news_rss_url("economía Córdoba", language="es-419", country="AR")

    assert url.startswith("https://news.google.com/rss/search?")
    assert "q=econom%C3%ADa+C%C3%B3rdoba" in url
    assert "hl=es-419" in url
    assert "gl=AR" in url
    assert "ceid=AR%3Aes" in url


@pytest.mark.parametrize("bad_query", ["", "   \n\t"])
def test_build_google_news_rss_url_rejects_blank_query(bad_query: str) -> None:
    with pytest.raises(ValueError, match="query"):
        build_google_news_rss_url(bad_query)


def test_get_default_rss_urls_includes_google_news_and_deduplicated_extras() -> None:
    urls = get_default_rss_urls(
        DEFAULT_RSS_QUERY,
        extra_feeds=[
            "https://feed1.example.com/rss",
            "   ",
            "https://feed1.example.com/rss",
            "https://feed2.example.com/rss",
        ],
    )

    assert len(urls) == 3
    assert urls[0].startswith("https://news.google.com/rss/search?")
    assert urls[1] == "https://feed1.example.com/rss"
    assert urls[2] == "https://feed2.example.com/rss"


# ---------------------------------------------------------------------------
# parse_rss_feed
# ---------------------------------------------------------------------------


def test_parse_rss_feed_extracts_valid_items_and_skips_malformed_entries() -> None:
    items = parse_rss_feed(SAMPLE_RSS_XML)

    assert len(items) == 2
    first, second = items

    assert first.title == "La inflación en Córdoba se ubicó en 2,8% en noviembre"
    assert first.source == "La Voz del Interior"
    assert first.published_at == datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    assert first.summary == "El índice de precios de Córdoba mostró una leve baja."
    assert first.url == "https://example.com/inflacion-cordoba"

    assert second.title == "Exportaciones agroindustriales cordobesas crecieron 5%"
    assert second.source == "Economía Córdoba - Google News"
    assert second.published_at is None
    assert second.summary == "Sin fecha publicada pero con resumen."


# ---------------------------------------------------------------------------
# filter_recent_items
# ---------------------------------------------------------------------------


def test_filter_recent_items_keeps_recent_and_handles_undated_flag() -> None:
    now = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    recent = NewsItem(
        title="Recent",
        url="https://example.com/recent",
        published_at=now - timedelta(hours=3),
    )
    boundary = NewsItem(
        title="Boundary",
        url="https://example.com/boundary",
        published_at=now - timedelta(hours=24),
    )
    old = NewsItem(
        title="Old",
        url="https://example.com/old",
        published_at=now - timedelta(hours=25),
    )
    undated = NewsItem(
        title="Undated",
        url="https://example.com/undated",
        published_at=None,
    )

    kept_strict = filter_recent_items([recent, boundary, old, undated], hours=24, now=now)
    assert [i.title for i in kept_strict] == ["Recent", "Boundary"]

    kept_with_undated = filter_recent_items(
        [recent, boundary, old, undated],
        hours=24,
        now=now,
        include_undated=True,
    )
    assert [i.title for i in kept_with_undated] == ["Recent", "Boundary", "Undated"]


@pytest.mark.parametrize("bad_hours", [0, -1, -24])
def test_filter_recent_items_rejects_non_positive_hours(bad_hours: int) -> None:
    with pytest.raises(ValueError, match="hours"):
        filter_recent_items([], hours=bad_hours)


# ---------------------------------------------------------------------------
# fetch_rss_feeds
# ---------------------------------------------------------------------------


def test_fetch_rss_feeds_isolates_per_feed_errors() -> None:
    ok_response = MagicMock()
    ok_response.text = SAMPLE_RSS_XML
    ok_response.raise_for_status.return_value = None

    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.side_effect = [
        httpx.ConnectError("Network unreachable"),
        ok_response,
    ]

    items = fetch_rss_feeds(
        ["https://broken.example.com/rss", "https://working.example.com/rss"],
        client=mock_client,
    )

    assert len(items) == 2
    assert mock_client.get.call_count == 2


# ---------------------------------------------------------------------------
# normalize_url, headline_similarity & deduplicate_items (#13)
# ---------------------------------------------------------------------------


def test_normalize_url_strips_tracking_params_fragments_and_normalizes_case() -> None:
    url_a = (
        "HTTPS://Example.COM/economia/nota/?utm_source=google&id=42"
        "&utm_medium=rss&fbclid=abc&page=2#section"
    )
    url_b = "https://example.com/economia/nota?page=2&id=42&oc=5&ref=home"

    assert normalize_url(url_a) == "https://example.com/economia/nota?id=42&page=2"
    assert normalize_url(url_a) == normalize_url(url_b)


def test_headline_similarity_handles_accents_paraphrases_and_unrelated_titles() -> None:
    identical_accent = headline_similarity(
        "La inflación en Córdoba subió 2,8% en noviembre",
        "La inflacion en Cordoba subio 2,8% en noviembre",
    )
    similar_paraphrase = headline_similarity(
        "Inflación en Córdoba: el IPC subió 2,8% en noviembre",
        "El IPC de Córdoba subió 2,8% en noviembre según Estadísticas",
    )
    unrelated = headline_similarity(
        "La inflación en Córdoba subió 2,8% en noviembre",
        "Nuevo récord de exportaciones automotrices hacia Brasil",
    )

    assert identical_accent == pytest.approx(1.0)
    assert similar_paraphrase >= 0.6
    assert unrelated < 0.3


@pytest.mark.parametrize("bad_threshold", [0.0, -0.5, 1.1])
def test_deduplicate_items_rejects_invalid_threshold(bad_threshold: float) -> None:
    with pytest.raises(ValueError, match="similarity_threshold"):
        deduplicate_items([], similarity_threshold=bad_threshold)


def test_deduplicate_items_collapses_exact_urls_keeping_richer_summary() -> None:
    t1 = datetime(2026, 12, 10, 10, 0, 0, tzinfo=UTC)
    short_item = NewsItem(
        title="Inflación Córdoba 2,8%",
        source="Medio A",
        published_at=t1,
        summary="Breve.",
        url="https://example.com/nota?utm_source=rss",
    )
    rich_item = NewsItem(
        title="Inflación Córdoba 2,8%",
        source="Medio A",
        published_at=t1,
        summary="Resumen mucho más completo sobre el índice de precios en Córdoba.",
        url="https://example.com/nota?fbclid=xyz#top",
    )

    deduped = deduplicate_items([short_item, rich_item])

    assert len(deduped) == 1
    assert deduped[0].summary == rich_item.summary
    assert deduped[0].related_urls == []


def test_deduplicate_items_clusters_similar_headlines_and_records_related_urls() -> None:
    t1 = datetime(2026, 12, 10, 11, 0, 0, tzinfo=UTC)
    item1 = NewsItem(
        title="La inflación en Córdoba subió 2,8% en noviembre",
        source="La Voz",
        published_at=t1,
        summary="Corto.",
        url="https://lavoz.example.com/inflacion-nov",
    )
    item2 = NewsItem(
        title="Inflación en Córdoba: subió 2,8% en noviembre",
        source="Cadena 3",
        published_at=t1,
        summary="Detalle completo de alimentos y servicios en la provincia de Córdoba.",
        url="https://cadena3.example.com/inflacion-cba",
    )
    unrelated = NewsItem(
        title="Exportaciones automotrices de Córdoba crecieron 12% interanual",
        source="Infonegocios",
        published_at=t1,
        summary="El sector automotor lideró los despachos.",
        url="https://infonegocios.example.com/autos",
    )

    deduped = deduplicate_items([item1, item2, unrelated], similarity_threshold=0.6)

    assert len(deduped) == 2
    assert deduped[0].source == "Cadena 3"
    assert deduped[0].url == "https://cadena3.example.com/inflacion-cba"
    assert deduped[0].related_urls == ["https://lavoz.example.com/inflacion-nov"]
    assert deduped[1].source == "Infonegocios"
    assert deduped[1].related_urls == []


# ---------------------------------------------------------------------------
# robots.txt, polite article fetching & paywall fallback (#14)
# ---------------------------------------------------------------------------


def _make_response(status_code: int, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    if status_code >= 400:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            f"HTTP {status_code}",
            request=httpx.Request("GET", "https://example.com"),
            response=httpx.Response(status_code),
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_is_allowed_by_robots_respects_disallow_and_caches_per_origin() -> None:
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.return_value = _make_response(
        200,
        "User-agent: *\nDisallow: /suscriptores/\nAllow: /economia/\n",
    )
    cache: dict = {}

    assert is_allowed_by_robots(
        "https://diario.example.com/economia/nota-1",
        client=mock_client,
        cache=cache,
    ) is True
    assert is_allowed_by_robots(
        "https://diario.example.com/suscriptores/nota-2",
        client=mock_client,
        cache=cache,
    ) is False
    # robots.txt fetched only once for the same origin.
    assert mock_client.get.call_count == 1


def test_is_allowed_by_robots_allows_when_robots_missing_404() -> None:
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.return_value = _make_response(404, "Not Found")

    assert is_allowed_by_robots(
        "https://open.example.com/article",
        client=mock_client,
        cache={},
    ) is True


def test_fetch_article_content_extracts_full_public_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = NewsItem(
        title="Inflación en Córdoba",
        source="Medio Abierto",
        summary="Resumen corto.",
        url="https://open.example.com/economia/inflacion",
    )
    long_body = (
        "El Índice de Precios al Consumidor de la provincia de Córdoba registró "
        "una variación del 2,8% en noviembre, impulsada principalmente por los "
        "rubros de alimentos, transporte y servicios regulados según datos oficiales "
        "publicados por la Dirección General de Estadística y Censos."
    )
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.side_effect = [
        _make_response(404),  # robots.txt
        _make_response(200, f"<html><body><article><p>{long_body}</p></article></body></html>"),
    ]
    monkeypatch.setattr(ingest_module.trafilatura, "extract", lambda _html: long_body)

    article = fetch_article_content(item, client=mock_client, robots_cache={})

    assert isinstance(article, IngestedArticle)
    assert article.access == "full"
    assert article.fallback_reason is None
    assert article.content == long_body
    assert article.item.url == item.url


def test_fetch_article_content_falls_back_when_disallowed_by_robots() -> None:
    item = NewsItem(
        title="Nota restringida",
        source="Diario Cerrado",
        summary="Resumen público desde RSS.",
        url="https://closed.example.com/privado/nota",
    )
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.return_value = _make_response(200, "User-agent: *\nDisallow: /\n")

    article = fetch_article_content(item, client=mock_client, robots_cache={})

    assert article.access == "summary_only"
    assert article.fallback_reason == "disallowed_by_robots"
    assert "Resumen público desde RSS." in article.content
    # Only robots.txt was requested; article URL was never fetched.
    assert mock_client.get.call_count == 1


@pytest.mark.parametrize("status_code", [401, 403])
def test_fetch_article_content_falls_back_on_paywall_http_status(
    status_code: int,
) -> None:
    item = NewsItem(
        title="Nota con muro de pago",
        source="La Voz",
        summary="Copete público del RSS.",
        url="https://paywall.example.com/economia/nota",
    )
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.side_effect = [
        _make_response(404),
        _make_response(status_code, "Subscribers only"),
    ]

    article = fetch_article_content(item, client=mock_client, robots_cache={})

    assert article.access == "summary_only"
    assert article.fallback_reason == f"http_{status_code}_restricted"
    assert "Copete público del RSS." in article.content


def test_fetch_article_content_falls_back_when_extracted_text_too_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = NewsItem(
        title="Nota truncada por paywall",
        source="Diario Local",
        summary="Resumen público RSS.",
        url="https://softwall.example.com/economia/nota",
    )
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.side_effect = [
        _make_response(404),
        _make_response(200, "<html><body><p>Suscribite para seguir leyendo.</p></body></html>"),
    ]
    monkeypatch.setattr(
        ingest_module.trafilatura,
        "extract",
        lambda _html: "Suscribite para seguir leyendo.",
    )

    article = fetch_article_content(item, client=mock_client, robots_cache={})

    assert article.access == "summary_only"
    assert article.fallback_reason == "short_or_paywalled_content"
    assert "Resumen público RSS." in article.content


def test_fetch_article_content_falls_back_on_network_timeout() -> None:
    item = NewsItem(
        title="Nota con timeout",
        source="Portal",
        summary="Resumen disponible.",
        url="https://slow.example.com/nota",
    )
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.side_effect = [
        _make_response(404),
        httpx.ReadTimeout("Timed out"),
    ]

    article = fetch_article_content(item, client=mock_client, robots_cache={})

    assert article.access == "summary_only"
    assert article.fallback_reason == "fetch_error"


def test_fetch_articles_enforces_max_articles_and_polite_delay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = [
        NewsItem(title=f"Nota {i}", summary="Resumen.", url=f"https://example.com/n{i}")
        for i in range(1, 5)
    ]
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.side_effect = [
        _make_response(404),  # robots.txt (cached for example.com)
        _make_response(200, "<html>ok1</html>"),
        _make_response(200, "<html>ok2</html>"),
    ]
    monkeypatch.setattr(ingest_module.trafilatura, "extract", lambda _h: "x" * 300)

    sleeps: list[float] = []
    articles = fetch_articles(
        items,
        max_articles=2,
        delay_seconds=1.5,
        sleep_fn=sleeps.append,
        client=mock_client,
    )

    assert len(articles) == 2
    assert all(a.access == "full" for a in articles)
    # Sleep called once between item 1 and item 2 (not before first or after last).
    assert sleeps == [1.5]


def test_fetch_articles_validates_arguments() -> None:
    with pytest.raises(ValueError, match="max_articles"):
        fetch_articles([], max_articles=0)
    with pytest.raises(ValueError, match="delay_seconds"):
        fetch_articles([], delay_seconds=-0.5)


# ---------------------------------------------------------------------------
# .txt writer & ingestion CLI (#15)
# ---------------------------------------------------------------------------


def test_slugify_title_strips_accents_punctuation_and_truncates() -> None:
    assert slugify_title("¡Inflación en Córdoba: subió 2,8%!") == "inflacion_en_cordoba_subio_2_8"
    assert slugify_title("   !!!   ") == "article"
    long_slug = slugify_title("a " * 50, max_length=20)
    assert len(long_slug) <= 20
    assert not long_slug.endswith("_")


def test_format_article_txt_includes_structured_header_and_optional_fields() -> None:
    item = NewsItem(
        title="La inflación en Córdoba subió 2,8%",
        source="La Voz del Interior",
        published_at=datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        summary="Copete público.",
        url="https://lavoz.example.com/inflacion",
        related_urls=["https://cadena3.example.com/inflacion"],
    )
    article = IngestedArticle(
        item=item,
        content="Copete público.",
        access="summary_only",
        fallback_reason="http_403_restricted",
    )

    text = format_article_txt(article)

    assert "Source: La Voz del Interior\n" in text
    assert "Date: 2026-12-10\n" in text
    assert "URL: https://lavoz.example.com/inflacion\n" in text
    assert "Access: summary_only\n" in text
    assert "Fallback-Reason: http_403_restricted\n" in text
    assert "Related-URLs: https://cadena3.example.com/inflacion\n" in text
    assert "\n---\nLa inflación en Córdoba subió 2,8%\n\nCopete público.\n" in text


def test_save_ingested_articles_writes_files_and_skips_existing(
    tmp_path: Path,
) -> None:
    item = NewsItem(
        title="Inflación en Córdoba 2,8%",
        source="Medio Local",
        published_at=datetime(2026, 12, 10, 10, 0, tzinfo=UTC),
        summary="Resumen.",
        url="https://example.com/nota",
    )
    article = IngestedArticle(item=item, content="Texto completo.", access="full")

    out_dir = tmp_path / "data_out"
    written1, skipped1 = save_ingested_articles([article], output_dir=out_dir)
    written2, skipped2 = save_ingested_articles([article], output_dir=out_dir)

    assert len(written1) == 1
    assert skipped1 == []
    assert written1[0].name == "2026-12-10_inflacion_en_cordoba_2_8.txt"
    assert written1[0].exists()
    assert written2 == []
    assert skipped2 == written1

    # Undated item falls back to reference_date.
    undated = IngestedArticle(
        item=NewsItem(title="Nota sin fecha", url="https://example.com/u"),
        content="Contenido.",
        access="full",
    )
    written3, _ = save_ingested_articles(
        [undated],
        output_dir=out_dir,
        reference_date=date(2026, 12, 11),
    )
    assert written3[0].name == "2026-12-11_nota_sin_fecha.txt"


def test_parse_args_defaults_and_overrides() -> None:
    defaults = parse_args([])
    assert defaults.output_dir is None
    assert defaults.date is None
    assert defaults.max_articles == DEFAULT_MAX_ARTICLES
    assert defaults.hours == DEFAULT_INGEST_HOURS
    assert defaults.query is None
    assert defaults.all_topics is False
    assert defaults.extra_feed == []
    assert get_daily_data_dir(date(2026, 12, 10)) == DEFAULT_INGEST_OUTPUT_DIR / "2026-12-10"

    custom = parse_args(
        [
            "-o",
            "custom_data",
            "--max-articles",
            "5",
            "--hours",
            "12",
            "--query",
            "dólar Córdoba",
            "--extra-feed",
            "https://f1.example.com/rss",
            "--extra-feed",
            "https://f2.example.com/rss",
            "--delay",
            "0.5",
        ]
    )
    assert custom.output_dir == Path("custom_data")
    assert custom.max_articles == 5
    assert custom.hours == 12
    assert custom.query == "dólar Córdoba"
    assert custom.extra_feed == [
        "https://f1.example.com/rss",
        "https://f2.example.com/rss",
    ]
    assert custom.delay == 0.5


def test_python_m_src_ingest_help_exits_zero() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "src.ingest", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "--output-dir" in completed.stdout
    assert "--max-articles" in completed.stdout
    assert "--hours" in completed.stdout
    assert "--query" in completed.stdout


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--max-articles", "0"],
        ["--hours", "-1"],
        ["--delay", "-0.5"],
        ["--query", "   "],
    ],
)
def test_main_rejects_invalid_cli_arguments_without_network(
    bad_args: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    mock_client = MagicMock(spec=httpx.Client)

    code = main(bad_args, client=mock_client)

    assert code != 0
    mock_client.get.assert_not_called()
    assert "Error:" in capsys.readouterr().err


def test_main_end_to_end_ingests_deduplicates_and_writes_txt_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Economía Córdoba</title>
      <item>
        <title>La inflación en Córdoba subió 2,8% en noviembre</title>
        <link>https://open.example.com/inflacion</link>
        <pubDate>Thu, 10 Dec 2026 12:00:00 GMT</pubDate>
        <description>Resumen público inflación.</description>
        <source url="https://open.example.com">Cadena 3</source>
      </item>
      <item>
        <title>Exportaciones de Córdoba crecieron 10% en el trimestre</title>
        <link>https://paywall.example.com/expo</link>
        <pubDate>Thu, 10 Dec 2026 11:00:00 GMT</pubDate>
        <description>Resumen público exportaciones.</description>
        <source url="https://paywall.example.com">La Voz</source>
      </item>
    </channel></rss>
    """
    full_body = "Texto completo del artículo económico de Córdoba. " * 10

    def fake_get(url: str, **_kwargs: object) -> MagicMock:
        if "news.google.com" in url:
            return _make_response(200, rss_xml)
        if url.endswith("/robots.txt"):
            return _make_response(404)
        if "open.example.com" in url:
            return _make_response(200, f"<html><body><p>{full_body}</p></body></html>")
        if "paywall.example.com" in url:
            return _make_response(403, "Subscribers only")
        return _make_response(404)

    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.side_effect = fake_get
    monkeypatch.setattr(
        ingest_module.trafilatura,
        "extract",
        lambda html: full_body if "Texto completo" in html else None,
    )

    out_dir = tmp_path / "ingested"
    now = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)

    code = main(
        ["--output-dir", str(out_dir), "--query", "economía Córdoba", "--delay", "0"],
        client=mock_client,
        now=now,
        sleep_fn=lambda _: None,
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "=== MacroPulse Ingestion Summary ===" in out
    assert "RSS entries discovered : 2" in out
    assert "Macro-relevant kept    : 2" in out
    assert "Full text            : 1" in out
    assert "Summary only         : 1" in out
    assert "Files written          : 2" in out
    assert isinstance(IngestSummary(0, 0, 0, 0, 0, 0, 0, 0, 0), IngestSummary)

    saved_files = sorted(out_dir.glob("*.txt"))
    assert len(saved_files) == 2
    contents = [p.read_text(encoding="utf-8") for p in saved_files]
    assert any("Access: full" in c and "URL: https://open.example.com/inflacion" in c for c in contents)
    assert any("Access: summary_only" in c and "URL: https://paywall.example.com/expo" in c for c in contents)


# ---------------------------------------------------------------------------
# Dual Argentina + Córdoba macro queries & single-company filter (#18)
# ---------------------------------------------------------------------------


def test_get_default_rss_urls_uses_dual_argentina_and_cordoba_queries_by_default() -> None:
    urls = get_default_rss_urls()

    assert len(DEFAULT_RSS_QUERIES) == 2
    assert len(urls) == 2
    assert all(u.startswith("https://news.google.com/rss/search?") for u in urls)
    assert any("Argentina" in u for u in urls)
    assert any("C%C3%B3rdoba" in u for u in urls)


def test_is_macroeconomic_item_accepts_macro_and_rejects_single_company_noise() -> None:
    arg_macro = NewsItem(
        title="El BCRA mantuvo la tasa de interés y el dólar oficial cerró estable",
        summary="El Banco Central busca consolidar reservas en Argentina.",
        url="https://example.com/arg-macro",
    )
    cba_macro = NewsItem(
        title="Recaudación: los dos motores de ingresos de Córdoba volvieron a caer",
        summary="La actividad económica y los ingresos brutos mostraron desaceleración.",
        url="https://example.com/cba-macro",
    )
    company_anniversary = NewsItem(
        title="Pegasus Aero Group celebra sus 60 años en Córdoba con una flota renovada",
        summary="La firma organizó un evento institucional por su aniversario.",
        url="https://example.com/pegasus",
    )
    product_launch = NewsItem(
        title="Empresa local lanza su nueva línea de helados con promoción bancaria",
        summary="Descuento exclusivo durante el fin de semana.",
        url="https://example.com/helados",
    )

    assert is_macroeconomic_item(arg_macro) is True
    assert is_macroeconomic_item(cba_macro) is True
    assert is_macroeconomic_item(company_anniversary) is False
    assert is_macroeconomic_item(product_launch) is False

    kept = filter_macroeconomic_items(
        [arg_macro, company_anniversary, cba_macro, product_launch]
    )
    assert [i.url for i in kept] == [arg_macro.url, cba_macro.url]


def test_main_filters_corporate_noise_by_default_and_allows_all_topics_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Economía</title>
      <item>
        <title>La inflación en Argentina bajó al 2,4% según el INDEC</title>
        <link>https://open.example.com/inflacion-arg</link>
        <pubDate>Thu, 10 Dec 2026 12:00:00 GMT</pubDate>
        <description>El IPC nacional desaceleró.</description>
      </item>
      <item>
        <title>Pegasus Aero Group celebra sus 60 años en Córdoba</title>
        <link>https://open.example.com/pegasus</link>
        <pubDate>Thu, 10 Dec 2026 11:00:00 GMT</pubDate>
        <description>Evento corporativo por aniversario.</description>
      </item>
    </channel></rss>
    """

    def fake_get(url: str, **_kwargs: object) -> MagicMock:
        if "news.google.com" in url:
            return _make_response(200, rss_xml)
        if url.endswith("/robots.txt"):
            return _make_response(404)
        return _make_response(200, "<html><body>short</body></html>")

    mock_client = MagicMock(spec=httpx.Client)
    mock_client.get.side_effect = fake_get
    monkeypatch.setattr(ingest_module.trafilatura, "extract", lambda _h: None)

    now = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)

    macro_dir = tmp_path / "macro_only"
    assert main(
        ["--output-dir", str(macro_dir), "--query", "economía", "--delay", "0"],
        client=mock_client,
        now=now,
        sleep_fn=lambda _: None,
    ) == 0
    assert len(list(macro_dir.glob("*.txt"))) == 1

    all_dir = tmp_path / "all_topics"
    assert main(
        [
            "--output-dir",
            str(all_dir),
            "--query",
            "economía",
            "--all-topics",
            "--delay",
            "0",
        ],
        client=mock_client,
        now=now,
        sleep_fn=lambda _: None,
    ) == 0
    assert len(list(all_dir.glob("*.txt"))) == 2
