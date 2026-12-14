import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

import fao_impact_monitor.data_source.government_report as government_report_module
from fao_impact_monitor.data_provider.web_scout_provider import (
    WebScoutResearchResult,
    WebSource,
)
from fao_impact_monitor.data_source.data_source import _DATA_SOURCE_CLS_REGISTRY
from fao_impact_monitor.data_source.data_source_config import DataSourceConfig
from fao_impact_monitor.data_source.government_report import (
    GovernmentReport,
    government_domain_suffixes,
)
from fao_impact_monitor.metric.metric import Metric
from fao_impact_monitor.utils.country import iso3_to_country_name


def _metric() -> Metric:
    return Metric(
        name="Banana production",
        description="National banana production and strategy.",
        example="Production reached 1 million tonnes.",
        data_sources=[
            DataSourceConfig.model_validate(
                {
                    "source": "GovernmentReport",
                    "scope": "national statistics",
                }
            )
        ],
    )


def _web_source(
    url: str,
    *,
    title: str | None = "National banana strategy",
    publisher: str | None = "Department for Environment, Food & Rural Affairs",
    content: str = "Banana strategy text",
    query: str = "banana strategy",
) -> WebSource:
    return WebSource(
        source_id="web:test",
        url=url,
        title=title,
        content=content,
        query=query,
        publisher=publisher,
        access_date="2026-01-15",
    )


def test_government_report_is_registered() -> None:
    assert _DATA_SOURCE_CLS_REGISTRY["GovernmentReport"] is GovernmentReport


def test_gbr_keeps_gov_uk_and_drops_other_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    kept = _web_source("https://www.gov.uk/banana")
    dropped = [
        _web_source("https://example.com/banana", title="Other banana note"),
        _web_source("https://evilgov.uk/banana", title="Lookalike host"),
        _web_source("https://www.gov.uk.example.com/banana", title="Nested label"),
        _web_source("notaurl", title="Unparsed"),
    ]

    async def fake_run_web_scout_research(
        query: str,
        *,
        include_domains: list[str] | None = None,
        domain_expertise: str | None = None,
        research_depth: str | dict[str, Any] = "standard",
        web_research_fn: Any = None,
    ) -> WebScoutResearchResult:
        del web_research_fn
        calls.append(
            {
                "query": query,
                "include_domains": include_domains,
                "domain_expertise": domain_expertise,
                "research_depth": research_depth,
            }
        )
        return WebScoutResearchResult(sources=[kept, *dropped])

    monkeypatch.setattr(
        "fao_impact_monitor.data_source.government_report.run_web_scout_research",
        fake_run_web_scout_research,
    )

    metric = _metric()
    results = asyncio.run(
        GovernmentReport().get_data(
            metric,
            metric.data_sources[0],
            "gbr",
            year_start=2020,
            year_end=2024,
        )
    )

    assert len(calls) == 1
    include_domains = calls[0]["include_domains"]
    assert include_domains == government_domain_suffixes("GBR")
    assert "gov.uk" in include_domains
    assert "gouv.fr" not in include_domains
    assert "gov" not in include_domains
    depth = calls[0]["research_depth"]
    assert isinstance(depth, dict)
    assert depth["max_iterations"] == 1
    assert "official" in str(depth["evaluator_extra_prompt"]).lower()
    assert calls[0]["domain_expertise"]
    country_name = iso3_to_country_name("GBR")
    assert metric.name in calls[0]["query"]
    assert metric.description in calls[0]["query"]
    assert "national statistics" in calls[0]["query"]
    assert country_name in calls[0]["query"]

    assert len(results) == 1
    result = results[0]
    assert result.source == "GovernmentReport"
    assert result.title == "National banana strategy"
    assert result.url == "https://www.gov.uk/banana"
    assert result.citation == ("National banana strategy (https://www.gov.uk/banana)")
    assert result.metadata["content"] == "Banana strategy text"
    assert result.metadata["query"] == "banana strategy"
    assert result.metadata["publisher"] == (
        "Department for Environment, Food & Rural Affairs"
    )


def test_empty_suffix_list_does_not_search(monkeypatch: pytest.MonkeyPatch) -> None:
    domains_path = Path(government_report_module.__file__).with_name(
        "government_domains.json"
    )
    domains = json.loads(domains_path.read_text(encoding="utf-8"))
    assert domains["DNK"] == []
    assert government_domain_suffixes("DNK") == []

    called = False

    async def fake_run_web_scout_research(
        query: str,
        *,
        include_domains: list[str] | None = None,
        domain_expertise: str | None = None,
        research_depth: str | dict[str, Any] = "standard",
        web_research_fn: Any = None,
    ) -> WebScoutResearchResult:
        del query, include_domains, domain_expertise, research_depth, web_research_fn
        nonlocal called
        called = True
        return WebScoutResearchResult()

    monkeypatch.setattr(
        "fao_impact_monitor.data_source.government_report.run_web_scout_research",
        fake_run_web_scout_research,
    )

    metric = _metric()
    results = asyncio.run(
        GovernmentReport().get_data(metric, metric.data_sources[0], "DNK")
    )

    assert results == []
    assert called is False


def test_host_ending_in_gov_letters_is_not_a_gov_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_run_web_scout_research(
        query: str,
        *,
        include_domains: list[str] | None = None,
        domain_expertise: str | None = None,
        research_depth: str | dict[str, Any] = "standard",
        web_research_fn: Any = None,
    ) -> WebScoutResearchResult:
        del (
            query,
            include_domains,
            domain_expertise,
            research_depth,
            web_research_fn,
        )
        return WebScoutResearchResult(
            sources=[
                _web_source("https://notgov.example/banana", title="Not government"),
                _web_source("https://notgov/banana", title="Bare notgov host"),
                _web_source(
                    "https://usda.gov/banana",
                    title="USDA banana note",
                    publisher=None,
                ),
            ]
        )

    monkeypatch.setattr(
        "fao_impact_monitor.data_source.government_report.run_web_scout_research",
        fake_run_web_scout_research,
    )

    metric = _metric()
    results = asyncio.run(
        GovernmentReport().get_data(metric, metric.data_sources[0], "USA")
    )

    assert [result.url for result in results] == ["https://usda.gov/banana"]
    assert "publisher" not in results[0].metadata
    assert results[0].metadata["content"] == "Banana strategy text"
    assert results[0].metadata["query"] == "banana strategy"
