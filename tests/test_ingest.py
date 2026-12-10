"""Offline unit tests for RSS news ingestion in src/ingest.py."""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import ValidationError

from src.ingest import (
    DEFAULT_RSS_QUERY,
    NewsItem,
    build_google_news_rss_url,
    deduplicate_items,
    fetch_rss_feeds,
    filter_recent_items,
    get_default_rss_urls,
    headline_similarity,
    normalize_url,
    parse_rss_feed,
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
