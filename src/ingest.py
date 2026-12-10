"""RSS news feed discovery and daily entry parsing for Córdoba economic news."""

from calendar import timegm
from datetime import UTC, datetime, timedelta
from html import unescape
import logging
import re
from typing import Any
from urllib.parse import urlencode, urlparse

import feedparser
import httpx
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

DEFAULT_RSS_QUERY: str = "economía Córdoba"
DEFAULT_RSS_LANGUAGE: str = "es-419"
DEFAULT_RSS_COUNTRY: str = "AR"
DEFAULT_USER_AGENT: str = (
    "MacroPulseBot/0.1 (+https://github.com/rfhfmnn/macropulse; polite RSS reader)"
)
DEFAULT_FETCH_TIMEOUT_SECONDS: float = 15.0

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _strip_html(raw: str) -> str:
    """Remove HTML tags, decode HTML entities, and collapse whitespace."""
    without_tags = _HTML_TAG_RE.sub(" ", raw)
    return _WHITESPACE_RE.sub(" ", unescape(without_tags)).strip()


class NewsItem(BaseModel):
    """Normalized representation of a single RSS news entry."""

    title: str = Field(..., description="Cleaned headline of the news article.")
    source: str = Field(
        default="Unknown",
        description="Name of the publishing outlet or feed.",
    )
    published_at: datetime | None = Field(
        default=None,
        description="Publication timestamp in UTC, or None if absent.",
    )
    summary: str = Field(
        default="",
        description="Plain-text summary or description from the RSS feed.",
    )
    url: str = Field(..., description="HTTP/HTTPS URL of the article.")
    related_urls: list[str] = Field(
        default_factory=list,
        description="Additional URLs covering the same story (populated during deduplication).",
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        cleaned = _WHITESPACE_RE.sub(" ", value).strip()
        if not cleaned:
            raise ValueError("title must not be empty or whitespace-only.")
        return cleaned

    @field_validator("source", mode="before")
    @classmethod
    def normalize_source(cls, value: Any) -> str:
        if value is None:
            return "Unknown"
        cleaned = _WHITESPACE_RE.sub(" ", str(value)).strip()
        return cleaned or "Unknown"

    @field_validator("published_at")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @field_validator("summary", mode="before")
    @classmethod
    def normalize_summary(cls, value: Any) -> str:
        if value is None:
            return ""
        return _strip_html(str(value))

    @field_validator("url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        cleaned = value.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("url must be a valid http or https URL.")
        return cleaned


def build_google_news_rss_url(
    query: str = DEFAULT_RSS_QUERY,
    *,
    language: str = DEFAULT_RSS_LANGUAGE,
    country: str = DEFAULT_RSS_COUNTRY,
) -> str:
    """Build a Google News RSS search URL for the given query and locale."""
    stripped_query = query.strip()
    if not stripped_query:
        raise ValueError("query must not be empty or whitespace-only.")

    lang = language.strip() or DEFAULT_RSS_LANGUAGE
    geo = country.strip().upper() or DEFAULT_RSS_COUNTRY
    base_lang = lang.split("-")[0]
    params = urlencode(
        {
            "q": stripped_query,
            "hl": lang,
            "gl": geo,
            "ceid": f"{geo}:{base_lang}",
        }
    )
    return f"https://news.google.com/rss/search?{params}"


def get_default_rss_urls(
    query: str = DEFAULT_RSS_QUERY,
    extra_feeds: list[str] | None = None,
) -> list[str]:
    """Return Google News RSS URL plus any non-empty, deduplicated extra feed URLs."""
    urls: list[str] = [build_google_news_rss_url(query)]
    seen = set(urls)

    if extra_feeds:
        for raw_url in extra_feeds:
            cleaned = raw_url.strip()
            if cleaned and cleaned not in seen:
                urls.append(cleaned)
                seen.add(cleaned)

    return urls


def _extract_entry_timestamp(entry: Any) -> datetime | None:
    """Extract a UTC datetime from feedparser's ``published_parsed`` or ``updated_parsed``."""
    struct_time = entry.get("published_parsed") or entry.get("updated_parsed")
    if struct_time is None:
        return None
    try:
        return datetime.fromtimestamp(timegm(struct_time), tz=UTC)
    except (OverflowError, OSError, TypeError, ValueError):
        return None


def _extract_entry_source(entry: Any, feed_title: str, default_source: str) -> str:
    """Resolve the outlet name for an RSS entry."""
    source_obj = entry.get("source")
    if isinstance(source_obj, dict):
        source_title = str(source_obj.get("title") or "").strip()
        if source_title:
            return source_title
    elif source_obj is not None:
        source_title = str(getattr(source_obj, "title", "") or "").strip()
        if source_title:
            return source_title

    cleaned_feed_title = feed_title.strip()
    if cleaned_feed_title:
        return cleaned_feed_title
    return default_source


def parse_rss_feed(
    xml_content: str,
    *,
    default_source: str = "Unknown",
) -> list[NewsItem]:
    """Parse raw RSS/Atom XML into validated ``NewsItem`` objects.

    Entries missing a valid title or HTTP/HTTPS link are skipped safely.
    """
    parsed = feedparser.parse(xml_content)
    feed_meta = getattr(parsed, "feed", {}) or {}
    feed_title = str(feed_meta.get("title", "") if isinstance(feed_meta, dict) else getattr(feed_meta, "title", "") or "")

    items: list[NewsItem] = []
    for entry in getattr(parsed, "entries", []):
        raw_title = str(entry.get("title") or "").strip()
        raw_link = str(entry.get("link") or "").strip()
        if not raw_title or not raw_link:
            continue

        raw_summary = entry.get("summary") or entry.get("description") or ""
        source = _extract_entry_source(entry, feed_title, default_source)
        published_at = _extract_entry_timestamp(entry)

        try:
            items.append(
                NewsItem(
                    title=raw_title,
                    source=source,
                    published_at=published_at,
                    summary=str(raw_summary),
                    url=raw_link,
                )
            )
        except ValueError as exc:
            logger.debug("Skipping invalid RSS entry %r: %s", raw_link, exc)

    return items


def filter_recent_items(
    items: list[NewsItem],
    *,
    hours: int = 24,
    now: datetime | None = None,
    include_undated: bool = False,
) -> list[NewsItem]:
    """Keep only ``NewsItem`` entries published within the last ``hours`` hours."""
    if hours <= 0:
        raise ValueError("hours must be a positive integer.")

    reference = now.astimezone(UTC) if now is not None and now.tzinfo is not None else (
        now.replace(tzinfo=UTC) if now is not None else datetime.now(UTC)
    )
    cutoff = reference - timedelta(hours=hours)

    filtered: list[NewsItem] = []
    for item in items:
        if item.published_at is None:
            if include_undated:
                filtered.append(item)
            continue
        if item.published_at >= cutoff:
            filtered.append(item)

    return filtered


def fetch_rss_feeds(
    feed_urls: list[str],
    *,
    client: httpx.Client | None = None,
    timeout: float = DEFAULT_FETCH_TIMEOUT_SECONDS,
) -> list[NewsItem]:
    """Fetch and parse one or more RSS feed URLs, isolating per-feed errors."""
    if not feed_urls:
        return []

    owns_client = client is None
    active_client = (
        client
        if client is not None
        else httpx.Client(
            headers={"User-Agent": DEFAULT_USER_AGENT},
            follow_redirects=True,
            timeout=timeout,
        )
    )

    collected: list[NewsItem] = []
    try:
        for feed_url in feed_urls:
            try:
                response = active_client.get(
                    feed_url,
                    headers={"User-Agent": DEFAULT_USER_AGENT},
                    timeout=timeout,
                )
                response.raise_for_status()
                collected.extend(parse_rss_feed(response.text))
            except Exception as exc:
                logger.warning("Failed to fetch RSS feed %s: %s", feed_url, exc)
    finally:
        if owns_client:
            active_client.close()

    return collected
