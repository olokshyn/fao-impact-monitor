"""Global reports can rank FAOSTAT countries and cover each one in text metrics."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from fao_impact_monitor import pipeline
from fao_impact_monitor.data_source.data_source import DataResult
from fao_impact_monitor.data_source.data_source_config import DataSourceConfig
from fao_impact_monitor.data_source.faostat import FAOSTAT, RankedCountry
from fao_impact_monitor.data_source.peer_reviewed import PeerReviewed
from fao_impact_monitor.metric.metric import Metric
from fao_impact_monitor.pipeline import _run_research


def _use_case(path: Path, *, n: int = 2) -> None:
    payload = {
        "name": "Ranking case",
        "topic": "Banana biomass",
        "data_filter": "banana evidence",
        "representative_countries": {
            "metric": "Banana production volume",
            "n": n,
        },
        "metrics": [
            {
                "name": "Banana production volume",
                "description": "National banana production.",
                "example": "India produces the most.",
                "unit": "t",
                "data_sources": [
                    {
                        "source": "FAOSTAT",
                        "dataset": "Production: Crops and livestock products",
                        "indicator": "Banana production",
                        "item_code": "486",
                        "element": "Production",
                        "element_code": "5510",
                        "unit": "t",
                        "exclusive": True,
                    }
                ],
            },
            {
                "name": "Importance for food security",
                "description": "How bananas matter for livelihoods.",
                "example": "Exports support livelihoods.",
                "data_sources": [
                    {"source": "PeerReviewed", "scope": "socioeconomic studies"},
                    {"source": "GovernmentReport", "scope": "national statistics"},
                ],
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class _Peer(PeerReviewed):
    def __init__(self) -> None:
        self.focus: list[list[str] | None] = []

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
        del metric, data_source_config, country_iso3, year_start, year_end
        self.focus.append(list(focus_iso3) if focus_iso3 is not None else None)
        return [
            DataResult(
                source=self.source,
                citation="India paper",
                metadata={
                    "dataset_name": "IND",
                    "content": "Banana income in India.",
                },
            )
        ]


class _Government:
    source = "GovernmentReport"

    def __init__(self) -> None:
        self.countries: list[str] = []

    async def get_data(
        self,
        metric: Any,
        config: Any,
        country_iso3: str,
        **kwargs: Any,
    ) -> list[DataResult]:
        del metric, config, kwargs
        self.countries.append(country_iso3)
        return [
            DataResult(
                source=self.source,
                citation=f"{country_iso3} official note",
                metadata={"content": f"Official note for {country_iso3}."},
            )
        ]


def _patch_sources(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ranked: list[RankedCountry],
) -> tuple[_Peer, _Government, list[int]]:
    peer = _Peer()
    government = _Government()
    rank_calls: list[int] = []
    faostat = FAOSTAT()

    def rank(self: FAOSTAT, config: Any, *, n: int) -> list[RankedCountry]:
        del self, config
        rank_calls.append(n)
        return ranked

    monkeypatch.setattr(FAOSTAT, "rank_countries", rank)

    def get_source(name: str) -> Any:
        if name == "FAOSTAT":
            return faostat
        if name == "PeerReviewed":
            return peer
        if name == "GovernmentReport":
            return government
        raise AssertionError(name)

    monkeypatch.setattr(pipeline, "get_data_source", get_source)
    return peer, government, rank_calls


def test_global_text_metric_covers_each_ranked_country(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_case = tmp_path / "case.json"
    _use_case(use_case)
    ranked = [
        RankedCountry("IND", "India", 30.0, 2024, "t"),
        RankedCountry("ECU", "Ecuador", 10.0, 2024, "t"),
    ]
    peer, government, rank_calls = _patch_sources(monkeypatch, ranked=ranked)
    captured: dict[str, Any] = {}

    async def fake_synthesis(**kwargs: Any) -> str:
        captured.update(kwargs)
        return "India and Ecuador summarized."

    monkeypatch.setattr(pipeline, "synthesize_documentary_answer", fake_synthesis)

    asyncio.run(
        _run_research(
            use_case_path=use_case,
            country_iso3="GLOBAL",
            metric_indices=[2],
            output_dir=tmp_path / "reports",
            max_parallel=1,
            web_research_enabled=False,
        )
    )

    assert rank_calls == [2]
    assert peer.focus == [["IND", "ECU"]]
    assert set(government.countries) == {"IND", "ECU"}
    assert captured["focus_countries"] == [("IND", "India"), ("ECU", "Ecuador")]
    assert captured["focus_year"] == 2024
    assert captured["focus_metric"] == "Banana production volume"
    assert "India (IND)" in captured["guidance"]
    assert "Ecuador (ECU)" in captured["guidance"]
    tagged = {
        result.metadata["dataset_name"]
        for result in captured["results"]
        if result.source == "GovernmentReport"
    }
    assert tagged == {"IND", "ECU"}
    selection = (tmp_path / "reports" / "representative-countries.md").read_text(
        encoding="utf-8"
    )
    assert "highest Banana production volume in 2024" in selection
    assert "| 1 | India | IND | 30.00 |" in selection
    assert "| 2 | Ecuador | ECU | 10.00 |" in selection


def test_country_run_does_not_rank_representative_countries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_case = tmp_path / "case.json"
    _use_case(use_case)
    peer, government, rank_calls = _patch_sources(monkeypatch, ranked=[])

    async def fake_synthesis(**kwargs: Any) -> str:
        del kwargs
        return "Costa Rica only."

    monkeypatch.setattr(pipeline, "synthesize_documentary_answer", fake_synthesis)

    asyncio.run(
        _run_research(
            use_case_path=use_case,
            country_iso3="CRI",
            metric_indices=[2],
            output_dir=tmp_path / "reports",
            max_parallel=1,
            web_research_enabled=False,
        )
    )

    assert rank_calls == []
    assert peer.focus == [None]
    assert government.countries == ["CRI"]
