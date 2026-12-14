"""Documentary evidence from official government websites."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fao_impact_monitor.data_provider.web_scout_provider import (
    WebSource,
    run_web_scout_research,
)
from fao_impact_monitor.data_source.data_source import DataResult, DataSource
from fao_impact_monitor.data_source.data_source_config import DataSourceConfig
from fao_impact_monitor.metric.metric import Metric
from fao_impact_monitor.utils.country import is_global_scope, iso3_to_country_name

_DOMAINS_FILE = Path(__file__).with_name("government_domains.json")


class GovernmentReportDataSourceConfig(DataSourceConfig):
    scope: str | None = None


class GovernmentReport(DataSource):
    source: str = "GovernmentReport"

    async def get_data(
        self,
        metric: Metric,
        data_source_config: DataSourceConfig,
        country_iso3: str,
        *,
        year_start: int | None = None,
        year_end: int | None = None,
    ) -> list[DataResult]:
        del year_start, year_end
        if is_global_scope(country_iso3):
            return []
        config = GovernmentReportDataSourceConfig.model_validate(
            data_source_config.model_dump()
        )
        suffixes = government_domain_suffixes(country_iso3)
        if not suffixes:
            return []

        country_name = iso3_to_country_name(country_iso3)
        query = _research_query(metric, config.scope, country_name)
        research = await run_web_scout_research(
            query,
            include_domains=suffixes,
            domain_expertise=(
                "Official government statistics, programmes, and regulations. "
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
                    "Keep official pages with statistics, programme descriptions, "
                    "or regulations for this country. Drop news roundups and pages "
                    "about a different country."
                ),
            },
        )
        return [
            DataResult(
                source=self.source,
                title=web_source.title,
                url=web_source.url,
                citation=_citation(web_source.title, web_source.url),
                metadata=_metadata(web_source),
            )
            for web_source in research.sources
            if _url_matches_suffixes(web_source.url, suffixes)
        ]


@lru_cache(maxsize=1)
def _load_government_domains() -> dict[str, tuple[str, ...]]:
    raw = json.loads(_DOMAINS_FILE.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("government_domains.json must be an object")
    domains: dict[str, tuple[str, ...]] = {}
    for code, suffixes in raw.items():
        if not isinstance(code, str) or not isinstance(suffixes, list):
            raise TypeError(
                f"government_domains.json entry {code!r} must be a list of suffixes"
            )
        if not all(isinstance(suffix, str) for suffix in suffixes):
            raise TypeError(
                f"government_domains.json suffixes for {code!r} must be strings"
            )
        domains[code.upper()] = tuple(suffixes)
    return domains


def government_domain_suffixes(country_iso3: str) -> list[str]:
    """Official government domain suffixes for an ISO 3166-1 alpha-3 code."""
    return list(_load_government_domains().get(country_iso3.upper(), []))


def _research_query(metric: Metric, scope: str | None, country_name: str) -> str:
    parts = [metric.name.strip(), metric.description.strip()]
    if scope and scope.strip():
        parts.append(scope.strip())
    parts.append(country_name.strip())
    parts.append(
        "Official statistics, programmes, or regulations that answer this "
        "for the country. Prefer numbers and years."
    )
    return " ".join(part for part in parts if part)


def _normalized_suffix(suffix: str) -> str:
    return suffix.strip().lstrip(".").rstrip(".").lower()


def _hostname(url: str) -> str | None:
    try:
        hostname = urlparse(url).hostname
    except ValueError:
        return None
    if not isinstance(hostname, str) or not hostname:
        return None
    return hostname.rstrip(".").lower()


def _hostname_matches(hostname: str, suffix: str) -> bool:
    normalized = _normalized_suffix(suffix)
    if not normalized:
        return False
    return hostname == normalized or hostname.endswith("." + normalized)


def _url_matches_suffixes(url: str, suffixes: list[str]) -> bool:
    hostname = _hostname(url)
    if hostname is None:
        return False
    return any(_hostname_matches(hostname, suffix) for suffix in suffixes)


def _citation(title: str | None, url: str) -> str:
    if title and title.strip():
        return f"{title.strip()} ({url})"
    return url


def _metadata(source: WebSource) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "content": source.content,
        "query": source.query,
    }
    if source.publisher and source.publisher.strip():
        metadata["publisher"] = source.publisher
    return metadata
