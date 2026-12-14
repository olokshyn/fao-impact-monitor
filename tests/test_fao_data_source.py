from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fao_ai_tools.config import TellusConfig
from fao_ai_tools.tellus.models import TellusChunk

from fao_impact_monitor.data_source.data_source import _DATA_SOURCE_CLS_REGISTRY
from fao_impact_monitor.data_source.fao import FAO, FAODataSourceConfig
from fao_impact_monitor.metric.metric import Metric
from fao_impact_monitor.utils.country import iso3_to_country_name

_METRIC_NAME = "Banana production"
_METRIC_DESCRIPTION = "Volume of bananas produced."
_SCOPE = "socioeconomic studies and banana market reviews"
_COUNTRY_ISO3 = "KEN"


def _metric(scope: str | None = None) -> tuple[Metric, FAODataSourceConfig]:
    config = FAODataSourceConfig(source="FAO", scope=scope)
    metric = Metric(
        name=_METRIC_NAME,
        description=_METRIC_DESCRIPTION,
        example="Kenya produced 1.8 million tonnes of bananas in 2023.",
        data_sources=[config],
    )
    return metric, config


def _patch_search(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[TellusChunk],
) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    async def fake_search_tellus(query: str, **kwargs: Any) -> list[TellusChunk]:
        captured.append({"query": query, **kwargs})
        return chunks

    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.search_tellus",
        fake_search_tellus,
    )
    return captured


def test_import_registers_fao() -> None:
    assert _DATA_SOURCE_CLS_REGISTRY["FAO"] is FAO


def test_get_data_maps_tellus_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    country = iso3_to_country_name(_COUNTRY_ISO3)
    chunk = TellusChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        content="Yields fell after the drought.",
        page_number=3,
        section_title="Markets",
        document_title="Banana market review",
        document_url="https://openknowledge.fao.org/banana",
        publication_year=2024,
    )
    captured = _patch_search(monkeypatch, [chunk])
    metric, config = _metric(scope=_SCOPE)

    results = asyncio.run(
        FAO().get_data(
            metric,
            config,
            _COUNTRY_ISO3,
            year_start=2020,
            year_end=2024,
        )
    )

    assert len(captured) == 1
    call = captured[0]
    assert call["query"].index(_METRIC_NAME) < call["query"].index(_METRIC_DESCRIPTION)
    assert call["query"].index(_METRIC_DESCRIPTION) < call["query"].index(_SCOPE)
    assert call["query"].index(_SCOPE) < call["query"].index(country)
    assert call["keywords"] == [country]
    assert call["min_year"] == 2020
    assert "year_end" not in call
    assert isinstance(call["config"], TellusConfig)
    assert len(results) == 1
    result = results[0]
    assert result.source == "FAO"
    assert result.title == "Banana market review"
    assert result.url == "https://openknowledge.fao.org/banana"
    assert (
        result.citation
        == "Banana market review (2024), p. 3. https://openknowledge.fao.org/banana"
    )
    assert result.metadata == {
        "document_id": "doc-1",
        "chunk_id": "chunk-1",
        "content": "Yields fell after the drought.",
        "section_title": "Markets",
        "publication_year": 2024,
    }


def test_get_data_falls_back_to_bearer_search_when_tellus_auth_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fao_ai_tools.tellus import TellusAuthenticationError

    async def fail_search(*args: object, **kwargs: object) -> list[TellusChunk]:
        del args, kwargs
        raise TellusAuthenticationError("missing client")

    captured: dict[str, Any] = {}

    async def fake_bearer(
        query: str,
        countries: list[str] | None = None,
        *,
        config: object = None,
    ) -> dict[str, Any]:
        captured["query"] = query
        captured["countries"] = countries
        del config
        return {
            "chunks": [
                {
                    "document_id": "doc-9",
                    "chunk_id": "c9",
                    "content": "Uganda harvested 600 000 tonnes.",
                    "document_title": "Banana note",
                    "document_url": "https://openknowledge.fao.org/note",
                    "page_num": 4,
                    "publication_year": 2023,
                }
            ]
        }

    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.search_tellus",
        fail_search,
    )
    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.tellus_search_chunks",
        fake_bearer,
    )
    metric, config = _metric()
    results = asyncio.run(FAO().get_data(metric, config, "UGA"))
    assert captured["countries"] == ["UGA"]
    assert len(results) == 1
    assert results[0].title == "Banana note"
    assert "600 000 tonnes" in results[0].metadata["content"]
    assert results[0].citation.startswith("Banana note (2023) p. 4")


def test_get_data_uses_stored_tellus_chunks_when_tellus_auth_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fao_ai_tools.tellus import TellusAuthenticationError

    from fao_impact_monitor.data_provider.tellus_provider import (
        TellusAuthenticationError as BearerAuthenticationError,
    )
    from fao_impact_monitor.data_source.data_source import DataResult

    async def fail_search(*args: object, **kwargs: object) -> list[TellusChunk]:
        del args, kwargs
        raise TellusAuthenticationError("missing client")

    async def fail_bearer(*args: object, **kwargs: object) -> dict[str, Any]:
        del args, kwargs
        raise BearerAuthenticationError("expired")

    captured: dict[str, Any] = {}

    async def fake_stored(**kwargs: Any) -> list[DataResult]:
        captured.update(kwargs)
        return [
            DataResult(
                source="FAO",
                title="Banana residues in Costa Rica",
                citation="Banana residues in Costa Rica (2021)",
                metadata={"content": "Processing plants leave rachis and skins."},
            )
        ]

    async def fail_web(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        raise AssertionError("website search should not run when chunks exist")

    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.search_tellus",
        fail_search,
    )
    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.tellus_search_chunks",
        fail_bearer,
    )
    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.search_evidence_chunks",
        fake_stored,
    )
    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.run_web_scout_research",
        fail_web,
    )
    metric, config = _metric()
    results = asyncio.run(FAO().get_data(metric, config, "cri"))
    assert captured["dataset_name"] == "CRI"
    assert captured["src_type"] == "tellus"
    assert results[0].title == "Banana residues in Costa Rica"


def test_get_data_searches_fao_websites_when_tellus_auth_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fao_ai_tools.tellus import TellusAuthenticationError

    from fao_impact_monitor.data_provider.tellus_provider import (
        TellusAuthenticationError as BearerAuthenticationError,
    )
    from fao_impact_monitor.data_provider.web_scout_provider import WebSource

    async def fail_search(*args: object, **kwargs: object) -> list[TellusChunk]:
        del args, kwargs
        raise TellusAuthenticationError("missing client")

    async def fail_bearer(*args: object, **kwargs: object) -> dict[str, Any]:
        del args, kwargs
        raise BearerAuthenticationError("expired")

    captured: dict[str, Any] = {}

    async def fake_web(query: str, **kwargs: Any) -> Any:
        captured["query"] = query
        captured["domains"] = kwargs.get("include_domains")
        return type(
            "Result",
            (),
            {
                "sources": [
                    WebSource(
                        source_id="s1",
                        url="https://openknowledge.fao.org/banana",
                        title="Banana biomass note",
                        content="Uganda uses banana pseudostems for fibre.",
                        query=query,
                        access_date="2026-11-24",
                        publisher="FAO",
                    ),
                    WebSource(
                        source_id="s2",
                        url="https://example.org/not-fao",
                        title="Other",
                        content="Ignore this page.",
                        query=query,
                        access_date="2026-11-24",
                    ),
                ]
            },
        )()

    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.search_tellus",
        fail_search,
    )
    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.tellus_search_chunks",
        fail_bearer,
    )

    async def no_stored(**kwargs: object) -> list[object]:
        del kwargs
        return []

    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.search_evidence_chunks",
        no_stored,
    )
    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.run_web_scout_research",
        fake_web,
    )
    metric, config = _metric()
    results = asyncio.run(FAO().get_data(metric, config, "UGA"))
    assert captured["domains"] == ["fao.org"]
    assert "Banana production" in captured["query"]
    assert "Republic of Uganda" in captured["query"] or "Uganda" in captured["query"]
    assert len(results) == 1
    assert results[0].title == "Banana biomass note"
    assert "pseudostems" in results[0].metadata["content"]


def test_get_data_empty_returns_no_results(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _patch_search(monkeypatch, [])
    metric, config = _metric()

    results = asyncio.run(FAO().get_data(metric, config, _COUNTRY_ISO3))

    assert len(captured) == 1
    assert results == []


def test_get_data_omits_min_year_when_year_start_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _patch_search(monkeypatch, [])
    metric, config = _metric()

    asyncio.run(
        FAO().get_data(
            metric,
            config,
            _COUNTRY_ISO3,
            year_start=None,
            year_end=2024,
        )
    )

    assert len(captured) == 1
    assert "min_year" not in captured[0]
    assert captured[0].get("min_year") is None


def test_get_data_includes_scope_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _patch_search(monkeypatch, [])
    metric, config = _metric(scope=_SCOPE)

    asyncio.run(FAO().get_data(metric, config, _COUNTRY_ISO3))

    assert _SCOPE in captured[0]["query"]


@pytest.mark.parametrize("scope", [None, "", "   "])
def test_get_data_omits_empty_scope(
    monkeypatch: pytest.MonkeyPatch,
    scope: str | None,
) -> None:
    country = iso3_to_country_name(_COUNTRY_ISO3)
    captured = _patch_search(monkeypatch, [])
    metric, config = _metric(scope=scope)

    asyncio.run(FAO().get_data(metric, config, _COUNTRY_ISO3))

    query = captured[0]["query"]
    assert _METRIC_NAME in query
    assert _METRIC_DESCRIPTION in query
    assert country in query
    assert _SCOPE not in query
    assert "None" not in query


def test_focus_countries_search_stored_tellus_for_each_country(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_stored(**kwargs: Any) -> list[Any]:
        captured.update(kwargs)
        return []

    async def fail_tellus(*args: object, **kwargs: object) -> list[TellusChunk]:
        del args, kwargs
        raise AssertionError("live Tellus search should not run for the focus set")

    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.search_evidence_chunks",
        fake_stored,
    )
    monkeypatch.setattr(
        "fao_impact_monitor.data_source.fao.search_tellus",
        fail_tellus,
    )
    metric, config = _metric()

    results = asyncio.run(
        FAO().get_data(metric, config, "GLOBAL", focus_iso3=["ind", "ecu"])
    )

    assert results == []
    assert captured["dataset_name"] is None
    assert captured["dataset_names"] == ["IND", "ECU"]
    assert captured["src_type"] == "tellus"
    assert "representative producing countries" in captured["query"]
