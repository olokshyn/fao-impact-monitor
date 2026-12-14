"""Global reports can rank FAOSTAT countries and cover each one in text metrics."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from fao_impact_monitor import pipeline
from fao_impact_monitor.agent.researcher_agent import ResearcherOutput
from fao_impact_monitor.data_source.data_source import DataResult
from fao_impact_monitor.data_source.data_source_config import DataSourceConfig
from fao_impact_monitor.data_source.faostat import FAOSTAT, RankedCountry
from fao_impact_monitor.data_source.peer_reviewed import PeerReviewed
from fao_impact_monitor.metric.metric import Metric
from fao_impact_monitor.pipeline import _run_research

_APPROACH = {
    "global_questions": [
        "Banana valorization methods and challenges.",
        "Efficiency, advantages, and disadvantages of those methods.",
    ],
    "country_comparison": ("State the common pattern, the exceptions, and the reason."),
    "emerging_methods": "Peer-reviewed methods not yet implemented in practice.",
}


def _use_case(
    path: Path,
    *,
    n: int = 2,
    approach: bool = False,
    innovation: bool = False,
    researcher: bool = False,
) -> None:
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
            _text_metric(innovation=innovation, researcher=researcher),
        ],
    }
    if approach:
        payload["research_approach"] = _APPROACH
    path.write_text(json.dumps(payload), encoding="utf-8")


def _text_metric(*, innovation: bool, researcher: bool) -> dict[str, Any]:
    if researcher:
        return {
            "name": "Pathway family",
            "description": "The pathway family for each opportunity.",
            "example": "Fibre extraction is a material pathway.",
            "tags": ["synthesis"],
            "data_sources": [],
        }
    metric: dict[str, Any] = {
        "name": "Importance for food security",
        "description": "How bananas matter for livelihoods.",
        "example": "Exports support livelihoods.",
        "data_sources": [
            {"source": "PeerReviewed", "scope": "socioeconomic studies"},
            {"source": "GovernmentReport", "scope": "national statistics"},
        ],
    }
    if innovation:
        metric["name"] = "Emerging high-potential applications"
        metric["tags"] = ["innovation"]
    return metric


class _Peer(PeerReviewed):
    def __init__(self) -> None:
        self.focus: list[list[str] | None] = []
        self.corpus_questions: list[str | None] = []

    async def get_data(
        self,
        metric: Metric,
        data_source_config: DataSourceConfig,
        country_iso3: str,
        *,
        year_start: int | None = None,
        year_end: int | None = None,
        focus_iso3: Sequence[str] | None = None,
        corpus_question: str | None = None,
    ) -> list[DataResult]:
        del metric, data_source_config, country_iso3, year_start, year_end
        self.focus.append(list(focus_iso3) if focus_iso3 is not None else None)
        self.corpus_questions.append(corpus_question)
        if corpus_question:
            return [
                DataResult(
                    source=self.source,
                    citation="Laboratory paper",
                    metadata={
                        "corpus_search": True,
                        "content": "A laboratory fermentation route.",
                    },
                )
            ]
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
    assert captured["comparison_instruction"] is None
    assert captured["global_picture"] is None
    assert captured["emerging_methods"] is False
    assert not (tmp_path / "reports" / "global-picture.md").is_file()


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
    assert peer.corpus_questions == [None]
    assert government.countries == ["CRI"]


def _patch_global_picture(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def fake_search(**kwargs: Any) -> list[DataResult]:
        calls.append(kwargs)
        return [
            DataResult(
                source=str(kwargs["source"]),
                citation=str(kwargs["source"]),
                metadata={"chunk_text": "Fibre extraction is used worldwide."},
            )
        ]

    async def fake_picture(
        *,
        questions: Sequence[str],
        results: list[DataResult],
    ) -> str:
        assert [question for question in questions] == _APPROACH["global_questions"]
        assert results
        return "Worldwide, fibre extraction is used."

    monkeypatch.setattr(pipeline, "search_corpus_chunks", fake_search)
    monkeypatch.setattr(pipeline, "synthesize_global_picture", fake_picture)
    return calls


def test_global_approach_writes_the_picture_before_country_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_case = tmp_path / "case.json"
    _use_case(use_case, approach=True)
    ranked = [
        RankedCountry("IND", "India", 30.0, 2024, "t"),
        RankedCountry("ECU", "Ecuador", 10.0, 2024, "t"),
    ]
    peer, _, _ = _patch_sources(monkeypatch, ranked=ranked)
    calls = _patch_global_picture(monkeypatch)
    captured: dict[str, Any] = {}

    async def fake_synthesis(**kwargs: Any) -> str:
        captured.update(kwargs)
        return "India and Ecuador compared."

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

    picture = (tmp_path / "reports" / "global-picture.md").read_text(encoding="utf-8")
    assert picture.startswith("## Global picture\n")
    assert "Worldwide, fibre extraction is used." in picture
    assert captured["global_picture"] == "Worldwide, fibre extraction is used."
    assert captured["comparison_instruction"] == _APPROACH["country_comparison"]
    assert "common pattern" in captured["guidance"]
    assert captured["emerging_methods"] is False
    assert peer.focus == [["IND", "ECU"]]
    assert peer.corpus_questions == [None]
    assert {call["source"] for call in calls} == {"FAO", "PeerReviewed"}
    assert {call["src_type"] for call in calls} == {"tellus", "literature"}
    assert {call["query"] for call in calls} == set(_APPROACH["global_questions"])


def test_innovation_metric_searches_peer_reviewed_without_a_country_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_case = tmp_path / "case.json"
    _use_case(use_case, approach=True, innovation=True)
    ranked = [
        RankedCountry("IND", "India", 30.0, 2024, "t"),
        RankedCountry("ECU", "Ecuador", 10.0, 2024, "t"),
    ]
    peer, government, _ = _patch_sources(monkeypatch, ranked=ranked)
    _patch_global_picture(monkeypatch)
    captured: dict[str, Any] = {}

    async def fake_synthesis(**kwargs: Any) -> str:
        captured.update(kwargs)
        return "A laboratory route is not yet in practice."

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

    assert peer.focus == [None]
    assert peer.corpus_questions == [_APPROACH["emerging_methods"]]
    assert set(government.countries) == {"IND", "ECU"}
    assert captured["emerging_methods"] is True
    assert any(
        result.metadata.get("corpus_search") is True for result in captured["results"]
    )


def test_researcher_metric_receives_the_global_picture_as_framing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_case = tmp_path / "case.json"
    _use_case(use_case, approach=True, researcher=True)
    ranked = [RankedCountry("IND", "India", 30.0, 2024, "t")]
    _patch_sources(monkeypatch, ranked=ranked)
    _patch_global_picture(monkeypatch)
    captured: dict[str, Any] = {}

    async def fake_research(**kwargs: Any) -> ResearcherOutput:
        captured.update(kwargs)
        return ResearcherOutput(
            status="cannot_answer",
            country="all countries",
            metric_name=kwargs["metric"].name,
            final_summary="",
            research_iterations=1,
        )

    monkeypatch.setattr(pipeline, "research", fake_research)

    asyncio.run(
        _run_research(
            use_case_path=use_case,
            country_iso3="GLOBAL",
            metric_indices=[2],
            output_dir=tmp_path / "reports",
            max_parallel=1,
            use_fao_repo=False,
            web_research_enabled=True,
        )
    )

    guidance = captured["guidance"]
    assert "Worldwide, fibre extraction is used." in guidance
    assert "common pattern" in guidance
    assert "validated claims" in guidance


def test_country_run_ignores_the_global_research_approach(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_case = tmp_path / "case.json"
    _use_case(use_case, approach=True)
    _patch_sources(monkeypatch, ranked=[])

    async def fail_search(**kwargs: Any) -> list[DataResult]:
        del kwargs
        raise AssertionError("country run must not search the global picture")

    monkeypatch.setattr(pipeline, "search_corpus_chunks", fail_search)

    async def fake_synthesis(**kwargs: Any) -> str:
        assert kwargs["comparison_instruction"] is None
        assert kwargs["global_picture"] is None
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

    assert not (tmp_path / "reports" / "global-picture.md").is_file()
