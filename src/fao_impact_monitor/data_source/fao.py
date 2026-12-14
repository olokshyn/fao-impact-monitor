from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

from fao_ai_tools.config import TellusConfig
from fao_ai_tools.tellus import TellusAuthenticationError, search_tellus
from fao_ai_tools.tellus.models import TellusChunk

from fao_impact_monitor.data_provider.tellus_provider import (
    TellusAuthenticationError as BearerAuthenticationError,
)
from fao_impact_monitor.data_provider.tellus_provider import tellus_search_chunks
from fao_impact_monitor.data_provider.web_scout_provider import (
    WebScoutProviderError,
    run_web_scout_research,
)
from fao_impact_monitor.data_source.peer_reviewed import search_evidence_chunks
from fao_impact_monitor.metric.metric import Metric
from fao_impact_monitor.utils.country import is_global_scope, scope_label

from .data_source import DataResult, DataSource
from .data_source_config import DataSourceConfig

logger = logging.getLogger(__name__)


class FAODataSourceConfig(DataSourceConfig):
    scope: str | None = None


class FAO(DataSource):
    source: str = "FAO"

    async def get_data(
        self,
        metric: Metric,
        data_source_config: DataSourceConfig,
        country_iso3: str,
        *,
        year_start: int | None = None,
        year_end: int | None = None,
        focus_iso3: Sequence[str] | None = None,
    ) -> list[DataResult]:
        del year_end
        config = FAODataSourceConfig.model_validate(data_source_config.model_dump())
        if focus_iso3:
            query = _search_query(
                metric,
                config.scope,
                "representative producing countries",
            )
            return await _search_stored_tellus(
                query,
                dataset_name=None,
                dataset_names=[code.upper() for code in focus_iso3],
                top_k=len(focus_iso3),
            )
        country_name = scope_label(country_iso3)
        query = _search_query(metric, config.scope, country_name)
        if is_global_scope(country_iso3):
            stored = await _search_stored_tellus(
                query,
                dataset_name=None,
                top_k=_GLOBAL_TELLUS_TOP_K,
            )
            if stored:
                return stored
            return await _search_fao_web(_web_query(metric, config.scope, country_name))
        keywords = [country_name]
        tellus_config = TellusConfig()
        try:
            if year_start is None:
                chunks = await search_tellus(
                    query,
                    keywords=keywords,
                    config=tellus_config,
                )
            else:
                chunks = await search_tellus(
                    query,
                    min_year=year_start,
                    keywords=keywords,
                    config=tellus_config,
                )
        except TellusAuthenticationError:
            logger.warning(
                "Tellus client credentials were rejected; searching with the "
                "bearer-token API"
            )
            try:
                return await _search_with_bearer(query, country_iso3, year_start)
            except BearerAuthenticationError:
                logger.warning(
                    "Tellus bearer token was rejected; searching stored FAO chunks"
                )
                stored = await _search_stored_tellus(
                    query, dataset_name=country_iso3.upper()
                )
                if stored:
                    return stored
                logger.warning("No stored FAO chunks; searching FAO websites")
                return await _search_fao_web(
                    _web_query(metric, config.scope, country_name)
                )
        return [_to_data_result(chunk) for chunk in chunks]


def _search_query(metric: Metric, scope: str | None, country_name: str) -> str:
    parts = [metric.name, metric.description]
    if scope and scope.strip():
        parts.append(scope.strip())
    parts.append(country_name)
    parts.append(
        "Prefer figures, years, and place names that answer the metric for this country."
    )
    return " ".join(part.strip() for part in parts if part.strip())


_FAO_WEB_DOMAINS = ["fao.org"]
_STORED_TELLUS_TOP_K = 12
_GLOBAL_TELLUS_TOP_K = 30


def _web_query(metric: Metric, scope: str | None, country_name: str) -> str:
    parts = [metric.name, country_name]
    if scope and scope.strip():
        parts.append(scope.strip())
    return " ".join(part.strip() for part in parts if part.strip())


async def _search_stored_tellus(
    query: str,
    *,
    dataset_name: str | None,
    top_k: int = _STORED_TELLUS_TOP_K,
    dataset_names: Sequence[str] | None = None,
) -> list[DataResult]:
    try:
        return await search_evidence_chunks(
            query=query,
            dataset_name=dataset_name,
            src_type="tellus",
            top_k=top_k,
            source="FAO",
            dataset_names=dataset_names,
        )
    except Exception:
        logger.exception("Stored FAO chunk search failed for %s", dataset_name)
        return []


async def _search_fao_web(query: str) -> list[DataResult]:
    try:
        research = await run_web_scout_research(
            query,
            include_domains=_FAO_WEB_DOMAINS,
            domain_expertise=(
                "FAO publications, project pages, and statistics. "
                "Keep pages that state facts about this country and metric."
            ),
            research_depth={
                "max_iterations": 1,
                "queries_first": 2,
                "queries_followup": 0,
                "urls_first": 3,
                "urls_followup": 0,
                "hub_deepening_cap": 2,
                "evaluator_extra_prompt": (
                    "Keep FAO pages with figures, project descriptions, or "
                    "country findings. Drop pages about a different country."
                ),
            },
        )
    except WebScoutProviderError:
        logger.exception("FAO website search failed")
        return []
    return [
        DataResult(
            source="FAO",
            title=source.title,
            url=source.url,
            citation=_citation_web(source.title, source.url),
            metadata={
                "content": source.content,
                "query": source.query,
                "publisher": source.publisher,
            },
        )
        for source in research.sources
        if _host_is_fao(source.url)
    ]


def _host_is_fao(url: str) -> bool:
    host = urlparse(url).hostname
    if host is None:
        return False
    host = host.lower().rstrip(".")
    return host == "fao.org" or host.endswith(".fao.org")


def _citation_web(title: str | None, url: str) -> str:
    if title and title.strip():
        return f"{title.strip()} ({url})"
    return url


async def _search_with_bearer(
    query: str,
    country_iso3: str,
    year_start: int | None,
) -> list[DataResult]:
    from fao_impact_monitor.config import get_config

    config = get_config().tellus
    if year_start is not None:
        config = config.model_copy(update={"min_year": year_start})
    payload = await tellus_search_chunks(query, [country_iso3], config=config)
    raw_chunks = payload.get("chunks") or []
    if not isinstance(raw_chunks, list):
        return []
    results: list[DataResult] = []
    for raw in raw_chunks:
        if isinstance(raw, dict):
            result = _from_bearer_chunk(raw)
            if result is not None:
                results.append(result)
    return results


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _from_bearer_chunk(chunk: dict[str, Any]) -> DataResult | None:
    content = _text(chunk.get("content")) or _text(chunk.get("text"))
    if not content:
        return None
    title = (
        _text(chunk.get("document_title"))
        or _text(chunk.get("title"))
        or _text(chunk.get("title_english"))
    )
    url = (
        _text(chunk.get("document_url"))
        or _text(chunk.get("url"))
        or _text(chunk.get("handle_url"))
    )
    page = chunk.get("page_number", chunk.get("page_num"))
    page_number = page if isinstance(page, int) else None
    year = chunk.get("publication_year")
    citation_parts = [title] if title else []
    if isinstance(year, int):
        citation_parts.append(f"({year})")
    if page_number is not None:
        citation_parts.append(f"p. {page_number}")
    citation = " ".join(citation_parts).strip()
    if url:
        citation = f"{citation} {url}".strip()
    if not citation:
        citation = content[:160]
    metadata: dict[str, Any] = {
        "document_id": _text(chunk.get("document_id")),
        "chunk_id": _text(chunk.get("chunk_id")),
        "content": content,
        "section_title": _text(chunk.get("section_title")),
    }
    if isinstance(year, int):
        metadata["publication_year"] = year
    return DataResult(
        source="FAO",
        title=title or None,
        url=url or None,
        citation=citation,
        metadata=metadata,
    )


def _blank_to_none(value: str) -> str | None:
    stripped = value.strip()
    return stripped or None


def _citation(chunk: TellusChunk, title: str | None, url: str | None) -> str:
    if title and chunk.publication_year is not None:
        head = f"{title} ({chunk.publication_year})"
    elif title:
        head = title
    elif chunk.publication_year is not None:
        head = f"({chunk.publication_year})"
    else:
        head = ""

    if chunk.page_number is not None:
        page = f"p. {chunk.page_number}"
        body = f"{head}, {page}." if head else f"{page}."
    elif head:
        body = f"{head}."
    else:
        body = ""

    if url and body:
        return f"{body} {url}"
    return url or body


def _to_data_result(chunk: TellusChunk) -> DataResult:
    title = _blank_to_none(chunk.document_title)
    url = _blank_to_none(chunk.document_url)
    metadata: dict[str, Any] = {
        "document_id": chunk.document_id,
        "chunk_id": chunk.chunk_id,
        "content": chunk.content,
        "section_title": chunk.section_title,
    }
    if chunk.publication_year is not None:
        metadata["publication_year"] = chunk.publication_year
    return DataResult(
        source="FAO",
        title=title,
        url=url,
        citation=_citation(chunk, title, url),
        metadata=metadata,
    )
