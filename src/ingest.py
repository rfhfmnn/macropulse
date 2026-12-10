"""RSS news feed discovery and daily entry parsing for Córdoba economic news."""

import argparse
from calendar import timegm
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from difflib import SequenceMatcher
from html import unescape
import logging
from pathlib import Path
import re
import sys
import time
from typing import Any, Literal
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import feedparser
import httpx
from pydantic import BaseModel, Field, field_validator
import trafilatura

logger = logging.getLogger(__name__)

DEFAULT_RSS_QUERY: str = "economía Córdoba"
DEFAULT_RSS_QUERIES: tuple[str, ...] = (
    "macroeconomía OR inflación OR dólar OR BCRA OR PBI Argentina",
    "economía OR inflación OR recaudación OR empleo OR actividad económica Córdoba Argentina",
)
DEFAULT_RSS_LANGUAGE: str = "es-419"
DEFAULT_RSS_COUNTRY: str = "AR"
DEFAULT_USER_AGENT: str = (
    "MacroPulseBot/0.1 (+https://github.com/rfhfmnn/macropulse; polite RSS reader)"
)
DEFAULT_FETCH_TIMEOUT_SECONDS: float = 15.0
DEFAULT_INGEST_OUTPUT_DIR: Path = Path("data")
DEFAULT_INGEST_HOURS: int = 24
DEFAULT_MAX_ARTICLES: int = 10
DEFAULT_REQUEST_DELAY_SECONDS: float = 1.5
DEFAULT_MIN_FULL_TEXT_CHARS: int = 250
HEADER_DELIMITER: str = "---"

AccessStatus = Literal["full", "summary_only"]

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")

DEFAULT_SIMILARITY_THRESHOLD: float = 0.6
_TRACKING_PARAM_NAMES: frozenset[str] = frozenset(
    {"fbclid", "gclid", "ref", "mc_cid", "mc_eid", "oc"}
)
_STOPWORDS: frozenset[str] = frozenset(
    {
        # Spanish
        "a", "al", "con", "de", "del", "el", "en", "es", "la", "las", "lo",
        "los", "para", "por", "que", "se", "su", "sus", "un", "una", "unos",
        "unas", "y", "o",
        # English
        "a", "an", "and", "at", "by", "for", "from", "in", "is", "of", "on",
        "or", "the", "to", "with",
    }
)

# Normalized (lowercase, accent-stripped) macroeconomic signals (Argentina & Córdoba).
_MACRO_KEYWORDS: tuple[str, ...] = (
    "inflacion",
    "ipc",
    "deflacion",
    "precios al consumidor",
    "canasta basica",
    "dolar",
    "tipo de cambio",
    "brecha cambiaria",
    "cepo",
    "devaluacion",
    "bcra",
    "banco central",
    "reservas",
    "tasa de interes",
    "tasas de interes",
    "politica monetaria",
    "emision monetaria",
    "pbi",
    "pib",
    "producto bruto",
    "actividad economica",
    "emae",
    "recesion",
    "crecimiento economico",
    "desempleo",
    "empleo",
    "salarios",
    "paritarias",
    "poder adquisitivo",
    "masa de ingresos",
    "recaudacion",
    "deficit fiscal",
    "superavit fiscal",
    "superavit",
    "presupuesto",
    "impuestos",
    "ingresos brutos",
    "retenciones",
    "coparticipacion",
    "deuda publica",
    "riesgo pais",
    "fmi",
    "tarifas",
    "subsidios",
    "exportaciones",
    "importaciones",
    "balanza comercial",
    "comercio exterior",
    "industria",
    "construccion",
    "agro",
    "campo",
    "economia provincial",
    "economia argentina",
    "macroeconomia",
    "macroeconomico",
    "macroeconomica",
    "indec",
    "consumo masivo",
    "ventas minoristas",
    "pymes",
    "parques industriales",
    "credito",
    "inflacionaria",
    "gdp",
    "cpi",
    "interest rate",
    "central bank",
    "unemployment",
    "trade deficit",
)

# Single-company / promotional / corporate-PR signals to exclude unless strongly macro.
_CORPORATE_NOISE_PATTERNS: tuple[str, ...] = (
    "celebra sus",
    "cumple anos",
    "aniversario",
    "lanzamiento de",
    "lanza su nuevo",
    "lanza su nueva",
    "inaugura sucursal",
    "inauguro sucursal",
    "abre nueva sucursal",
    "nuevo ceo",
    "designo como ceo",
    "nombramiento",
    "premio a la",
    "fue premiada",
    "campana publicitaria",
    "patrocina",
    "sponsor oficial",
    "descuento exclusivo",
    "promocion bancaria",
    "black friday",
    "cyber monday",
)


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
    query: str | None = None,
    *,
    queries: list[str] | None = None,
    extra_feeds: list[str] | None = None,
) -> list[str]:
    """Return Google News RSS URLs for active queries plus deduplicated extra feeds.

    When neither ``query`` nor ``queries`` is provided, uses ``DEFAULT_RSS_QUERIES``
    covering both Argentina and Córdoba macroeconomics.
    """
    if queries is not None:
        active_queries = list(queries)
    elif query is not None:
        active_queries = [query]
    else:
        active_queries = list(DEFAULT_RSS_QUERIES)

    urls: list[str] = []
    seen: set[str] = set()

    for q in active_queries:
        rss_url = build_google_news_rss_url(q)
        if rss_url not in seen:
            urls.append(rss_url)
            seen.add(rss_url)

    if extra_feeds:
        for raw_url in extra_feeds:
            cleaned = raw_url.strip()
            if cleaned and cleaned not in seen:
                urls.append(cleaned)
                seen.add(cleaned)

    return urls


def _normalize_search_text(text: str) -> str:
    """Lowercase and strip accents/diacritics for deterministic keyword matching."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def is_macroeconomic_item(item: NewsItem) -> bool:
    """Return True if ``item`` reflects macroeconomic news rather than single-company PR."""
    haystack = _normalize_search_text(f"{item.title} {item.summary}")

    macro_hits = sum(
        1
        for kw in _MACRO_KEYWORDS
        if re.search(rf"\b{re.escape(kw)}\b", haystack) is not None
    )
    has_corporate_noise = any(pattern in haystack for pattern in _CORPORATE_NOISE_PATTERNS)

    if has_corporate_noise and macro_hits < 2:
        return False

    return macro_hits >= 1


def filter_macroeconomic_items(items: list[NewsItem]) -> list[NewsItem]:
    """Filter ``items`` to retain only macroeconomic news stories in original order."""
    return [item for item in items if is_macroeconomic_item(item)]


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


def normalize_url(url: str) -> str:
    """Normalize an HTTP/HTTPS URL for exact deduplication.

    Lowercases scheme and hostname, removes URL fragments, strips trailing
    slashes on non-root paths, removes common tracking query parameters
    (``utm_*``, ``fbclid``, ``gclid``, ``ref``, ``mc_cid``, ``mc_eid``, ``oc``),
    and sorts remaining query parameters deterministically.
    """
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") if parsed.path != "/" else "/"
    if not path:
        path = ""

    filtered_params = sorted(
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_PARAM_NAMES
    )
    query = urlencode(filtered_params)
    return urlunparse((scheme, netloc, path, "", query, ""))


def _normalize_headline_tokens(text: str) -> list[str]:
    """Strip accents, lowercase, remove punctuation and common stopwords."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    tokens = _WORD_RE.findall(ascii_text)
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    return filtered or tokens


def headline_similarity(a: str, b: str) -> float:
    """Return similarity score in ``[0.0, 1.0]`` between two headlines.

    Combines normalized token Jaccard overlap and ``SequenceMatcher`` ratio
    after accent stripping, lowercasing, and stopword removal.
    """
    tokens_a = _normalize_headline_tokens(a)
    tokens_b = _normalize_headline_tokens(b)
    if not tokens_a or not tokens_b:
        return 0.0

    set_a = set(tokens_a)
    set_b = set(tokens_b)
    jaccard = len(set_a & set_b) / len(set_a | set_b)
    seq_ratio = SequenceMatcher(None, " ".join(tokens_a), " ".join(tokens_b)).ratio()
    return max(jaccard, (jaccard + seq_ratio) / 2.0)


def _item_quality_key(item: NewsItem) -> tuple[int, float]:
    """Rank items so richer summaries and newer timestamps win cluster selection."""
    ts = item.published_at.timestamp() if item.published_at is not None else 0.0
    return (len(item.summary), ts)


def deduplicate_items(
    items: list[NewsItem],
    *,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[NewsItem]:
    """Remove exact URL duplicates and cluster near-duplicate headlines.

    For each cluster of similar stories, selects the most informative item as
    the representative and stores the other cluster members' distinct URLs in
    ``representative.related_urls``.
    """
    if not (0.0 < similarity_threshold <= 1.0):
        raise ValueError("similarity_threshold must be in (0.0, 1.0].")

    if not items:
        return []

    # Step 1: Collapse exact URL duplicates after normalization.
    by_url: dict[str, NewsItem] = {}
    ordered_urls: list[str] = []
    for item in items:
        norm = normalize_url(item.url)
        if norm not in by_url:
            by_url[norm] = item
            ordered_urls.append(norm)
        elif _item_quality_key(item) > _item_quality_key(by_url[norm]):
            by_url[norm] = item

    unique_items = [by_url[u] for u in ordered_urls]

    # Step 2: Cluster similar headlines and keep best representative per cluster.
    clusters: list[list[NewsItem]] = []
    for item in unique_items:
        matched_cluster: list[NewsItem] | None = None
        for cluster in clusters:
            if any(
                headline_similarity(item.title, existing.title) >= similarity_threshold
                for existing in cluster
            ):
                matched_cluster = cluster
                break
        if matched_cluster is not None:
            matched_cluster.append(item)
        else:
            clusters.append([item])

    results: list[NewsItem] = []
    for cluster in clusters:
        best = max(cluster, key=_item_quality_key)
        best_norm_url = normalize_url(best.url)
        related: list[str] = []
        seen_related: set[str] = {best_norm_url}

        for existing_rel in best.related_urls:
            rel_norm = normalize_url(existing_rel)
            if rel_norm not in seen_related:
                related.append(existing_rel)
                seen_related.add(rel_norm)

        for member in cluster:
            member_norm = normalize_url(member.url)
            if member_norm not in seen_related:
                related.append(member.url)
                seen_related.add(member_norm)

        results.append(best.model_copy(update={"related_urls": related}))

    return results


class IngestedArticle(BaseModel):
    """Downloaded article ready to be saved to disk as a ``.txt`` fixture."""

    item: NewsItem = Field(..., description="Original normalized RSS news item.")
    content: str = Field(
        ...,
        description="Extracted full article body or public RSS summary fallback.",
    )
    access: AccessStatus = Field(
        ...,
        description="Whether full public article text was extracted or only RSS summary.",
    )
    fallback_reason: str | None = Field(
        default=None,
        description="Optional reason code explaining why summary_only fallback was used.",
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("content must not be empty or whitespace-only.")
        return cleaned


def _fallback_text(item: NewsItem) -> str:
    """Build non-empty public fallback text from the RSS item's title and summary."""
    if item.summary and item.summary.lower() != item.title.lower():
        return f"{item.title}\n\n{item.summary}"
    return item.title


def is_allowed_by_robots(
    url: str,
    *,
    user_agent: str = DEFAULT_USER_AGENT,
    client: httpx.Client | None = None,
    cache: dict[str, RobotFileParser | None] | None = None,
    timeout: float = DEFAULT_FETCH_TIMEOUT_SECONDS,
) -> bool:
    """Check whether ``url`` is allowed by the host's ``robots.txt`` rules.

    Results are cached per ``<scheme>://<netloc>`` in ``cache`` when provided.
    If ``robots.txt`` is missing (HTTP 404) or unreachable, defaults to ``True``.
    """
    parsed = urlparse(url)
    origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"

    parser: RobotFileParser | None
    if cache is not None and origin in cache:
        parser = cache[origin]
    else:
        robots_url = f"{origin}/robots.txt"
        owns_client = client is None
        active_client = (
            client
            if client is not None
            else httpx.Client(
                headers={"User-Agent": user_agent},
                follow_redirects=True,
                timeout=timeout,
            )
        )
        parser = None
        try:
            response = active_client.get(
                robots_url,
                headers={"User-Agent": user_agent},
                timeout=timeout,
            )
            if response.status_code == 200:
                rp = RobotFileParser()
                rp.set_url(robots_url)
                rp.parse(response.text.splitlines())
                parser = rp
        except Exception as exc:
            logger.debug("Could not load robots.txt for %s: %s", origin, exc)
        finally:
            if owns_client:
                active_client.close()

        if cache is not None:
            cache[origin] = parser

    if parser is None:
        return True
    return parser.can_fetch(user_agent, url)


def fetch_article_content(
    item: NewsItem,
    *,
    client: httpx.Client | None = None,
    robots_cache: dict[str, RobotFileParser | None] | None = None,
    min_full_text_chars: int = DEFAULT_MIN_FULL_TEXT_CHARS,
    timeout: float = DEFAULT_FETCH_TIMEOUT_SECONDS,
) -> IngestedArticle:
    """Fetch public article text politely, falling back to RSS summary on paywall/errors."""
    if not is_allowed_by_robots(
        item.url,
        user_agent=DEFAULT_USER_AGENT,
        client=client,
        cache=robots_cache,
        timeout=timeout,
    ):
        return IngestedArticle(
            item=item,
            content=_fallback_text(item),
            access="summary_only",
            fallback_reason="disallowed_by_robots",
        )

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

    try:
        response = active_client.get(
            item.url,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            timeout=timeout,
        )
        if response.status_code in (401, 403):
            return IngestedArticle(
                item=item,
                content=_fallback_text(item),
                access="summary_only",
                fallback_reason=f"http_{response.status_code}_restricted",
            )
        response.raise_for_status()
        html = response.text
    except Exception as exc:
        logger.warning("Falling back to RSS summary for %s: %s", item.url, exc)
        return IngestedArticle(
            item=item,
            content=_fallback_text(item),
            access="summary_only",
            fallback_reason="fetch_error",
        )
    finally:
        if owns_client:
            active_client.close()

    extracted = trafilatura.extract(html)
    cleaned_body = extracted.strip() if extracted else ""
    if len(cleaned_body) < min_full_text_chars:
        return IngestedArticle(
            item=item,
            content=_fallback_text(item),
            access="summary_only",
            fallback_reason="short_or_paywalled_content",
        )

    return IngestedArticle(
        item=item,
        content=cleaned_body,
        access="full",
        fallback_reason=None,
    )


def fetch_articles(
    items: list[NewsItem],
    *,
    max_articles: int = DEFAULT_MAX_ARTICLES,
    delay_seconds: float = DEFAULT_REQUEST_DELAY_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
    client: httpx.Client | None = None,
    min_full_text_chars: int = DEFAULT_MIN_FULL_TEXT_CHARS,
    timeout: float = DEFAULT_FETCH_TIMEOUT_SECONDS,
) -> list[IngestedArticle]:
    """Fetch up to ``max_articles`` articles politely with inter-request delays."""
    if max_articles <= 0:
        raise ValueError("max_articles must be a positive integer.")
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative.")

    selected = items[:max_articles]
    if not selected:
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
    robots_cache: dict[str, RobotFileParser | None] = {}
    articles: list[IngestedArticle] = []

    try:
        for index, item in enumerate(selected):
            if index > 0 and delay_seconds > 0:
                sleep_fn(delay_seconds)
            articles.append(
                fetch_article_content(
                    item,
                    client=active_client,
                    robots_cache=robots_cache,
                    min_full_text_chars=min_full_text_chars,
                    timeout=timeout,
                )
            )
    finally:
        if owns_client:
            active_client.close()

    return articles


@dataclass(frozen=True)
class IngestSummary:
    """Aggregated counts returned by a daily RSS ingestion run."""

    discovered: int
    recent: int
    macro_filtered: int
    deduplicated: int
    fetched: int
    written: int
    skipped: int
    full_text: int
    summary_only: int


def slugify_title(title: str, *, max_length: int = 60) -> str:
    """Convert an article headline into a lowercase ASCII filesystem-safe slug."""
    decomposed = unicodedata.normalize("NFKD", title.lower())
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_text).strip("_")
    if max_length > 0 and len(slug) > max_length:
        slug = slug[:max_length].rstrip("_")
    return slug or "article"


def format_article_txt(article: IngestedArticle) -> str:
    """Format an ``IngestedArticle`` with a structured metadata header and body."""
    item = article.item
    date_str = item.published_at.date().isoformat() if item.published_at else "unknown"

    header_lines: list[str] = [
        f"Source: {item.source}",
        f"Date: {date_str}",
        f"URL: {item.url}",
        f"Access: {article.access}",
    ]
    if article.fallback_reason:
        header_lines.append(f"Fallback-Reason: {article.fallback_reason}")
    if item.related_urls:
        header_lines.append(f"Related-URLs: {', '.join(item.related_urls)}")

    body_lines: list[str] = [HEADER_DELIMITER, item.title, "", article.content]
    return "\n".join(header_lines + body_lines) + "\n"


def save_ingested_articles(
    articles: list[IngestedArticle],
    output_dir: Path = DEFAULT_INGEST_OUTPUT_DIR,
    *,
    reference_date: date | None = None,
) -> tuple[list[Path], list[Path]]:
    """Save ingested articles as ``YYYY-MM-DD_<slug>.txt`` files, skipping existing ones."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fallback_date = reference_date if reference_date is not None else datetime.now(UTC).date()

    written: list[Path] = []
    skipped: list[Path] = []

    for article in articles:
        article_date = (
            article.item.published_at.date()
            if article.item.published_at is not None
            else fallback_date
        )
        filename = f"{article_date.isoformat()}_{slugify_title(article.item.title)}.txt"
        target_path = output_dir / filename

        if target_path.exists():
            skipped.append(target_path)
            continue

        target_path.write_text(format_article_txt(article), encoding="utf-8")
        written.append(target_path)

    return written, skipped


def run_ingest(
    *,
    output_dir: Path = DEFAULT_INGEST_OUTPUT_DIR,
    query: str | None = None,
    queries: list[str] | None = None,
    extra_feeds: list[str] | None = None,
    hours: int = DEFAULT_INGEST_HOURS,
    max_articles: int = DEFAULT_MAX_ARTICLES,
    delay_seconds: float = DEFAULT_REQUEST_DELAY_SECONDS,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    macro_only: bool = True,
    now: datetime | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    client: httpx.Client | None = None,
) -> IngestSummary:
    """Run the full daily RSS ingestion pipeline from feed discovery to ``.txt`` files."""
    if hours <= 0:
        raise ValueError("hours must be a positive integer.")
    if max_articles <= 0:
        raise ValueError("max_articles must be a positive integer.")
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative.")

    feed_urls = get_default_rss_urls(
        query=query,
        queries=queries,
        extra_feeds=extra_feeds,
    )
    discovered_items = fetch_rss_feeds(feed_urls, client=client)
    recent_items = filter_recent_items(discovered_items, hours=hours, now=now)
    macro_items = (
        filter_macroeconomic_items(recent_items) if macro_only else list(recent_items)
    )
    deduped_items = deduplicate_items(
        macro_items,
        similarity_threshold=similarity_threshold,
    )
    articles = fetch_articles(
        deduped_items,
        max_articles=max_articles,
        delay_seconds=delay_seconds,
        sleep_fn=sleep_fn,
        client=client,
    )
    ref_date = now.astimezone(UTC).date() if now is not None and now.tzinfo is not None else (
        now.date() if now is not None else datetime.now(UTC).date()
    )
    written_paths, skipped_paths = save_ingested_articles(
        articles,
        output_dir=output_dir,
        reference_date=ref_date,
    )

    full_count = sum(1 for a in articles if a.access == "full")
    summary_only_count = sum(1 for a in articles if a.access == "summary_only")

    return IngestSummary(
        discovered=len(discovered_items),
        recent=len(recent_items),
        macro_filtered=len(macro_items),
        deduplicated=len(deduped_items),
        fetched=len(articles),
        written=len(written_paths),
        skipped=len(skipped_paths),
        full_text=full_count,
        summary_only=summary_only_count,
    )


def format_ingest_summary(summary: IngestSummary) -> str:
    """Format a concise human-readable summary of an ingestion run."""
    return "\n".join(
        [
            "=== MacroPulse Ingestion Summary ===",
            f"RSS entries discovered : {summary.discovered}",
            f"Recent entries kept    : {summary.recent}",
            f"Macro-relevant kept    : {summary.macro_filtered}",
            f"After deduplication    : {summary.deduplicated}",
            f"Articles fetched       : {summary.fetched}",
            f"  Full text            : {summary.full_text}",
            f"  Summary only         : {summary.summary_only}",
            f"Files written          : {summary.written}",
            f"Files skipped (exists) : {summary.skipped}",
        ]
    )


def get_daily_data_dir(
    run_date: date | None = None,
    base_dir: Path = DEFAULT_INGEST_OUTPUT_DIR,
) -> Path:
    """Return the date-partitioned ingestion directory ``<base_dir>/YYYY-MM-DD``."""
    target_date = run_date if run_date is not None else datetime.now().date()
    return base_dir / target_date.isoformat()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for the daily RSS news ingestion entrypoint."""
    parser = argparse.ArgumentParser(
        prog="macropulse-ingest",
        description="Fetch and deduplicate daily Córdoba economic news from RSS into data/YYYY-MM-DD/*.txt.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory to write ingested .txt files "
            f"(default: {DEFAULT_INGEST_OUTPUT_DIR}/YYYY-MM-DD)."
        ),
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Target ISO date YYYY-MM-DD for the daily data folder (default: today).",
    )
    parser.add_argument(
        "--max-articles",
        type=int,
        default=DEFAULT_MAX_ARTICLES,
        help=f"Maximum number of deduplicated articles to fetch (default: {DEFAULT_MAX_ARTICLES}).",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=DEFAULT_INGEST_HOURS,
        help=f"Lookback window in hours for recent articles (default: {DEFAULT_INGEST_HOURS}).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help=(
            "Optional custom Google News RSS search query "
            "(default: dual Argentina + Córdoba macroeconomic queries)."
        ),
    )
    parser.add_argument(
        "--all-topics",
        action="store_true",
        default=False,
        help="Disable macroeconomic filtering and keep all RSS entries.",
    )
    parser.add_argument(
        "--extra-feed",
        action="append",
        default=[],
        help="Additional RSS feed URL to include (can be specified multiple times).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_REQUEST_DELAY_SECONDS,
        help=(
            "Polite delay in seconds between article requests "
            f"(default: {DEFAULT_REQUEST_DELAY_SECONDS})."
        ),
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    *,
    client: httpx.Client | None = None,
    now: datetime | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Run the MacroPulse RSS ingestion CLI and return a process exit code."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s [%(name)s] %(message)s",
        stream=sys.stderr,
    )
    args = parse_args(argv)

    try:
        run_date: date | None = None
        if args.date is not None:
            run_date = date.fromisoformat(args.date.strip())
        elif now is not None:
            run_date = now.date()

        resolved_output_dir = (
            args.output_dir
            if args.output_dir is not None
            else get_daily_data_dir(run_date=run_date)
        )

        summary = run_ingest(
            output_dir=resolved_output_dir,
            query=args.query,
            extra_feeds=args.extra_feed,
            hours=args.hours,
            max_articles=args.max_articles,
            delay_seconds=args.delay,
            macro_only=not args.all_topics,
            now=now,
            sleep_fn=sleep_fn,
            client=client,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_ingest_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
