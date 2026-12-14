import asyncio
from typing import Any

import pytest

from fao_impact_monitor.agent.documentary_synthesizer import (
    synthesize_documentary_answer,
)
from fao_impact_monitor.data_source.data_source import DataResult
from fao_impact_monitor.metric.metric import Metric


def test_synthesis_cites_extracts_and_ignores_example_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str] = {}

    class FakeResponse:
        content = "Uganda's banana residues are used as mulch [1]."

    class FakeModel:
        async def ainvoke(self, messages: list[Any]) -> FakeResponse:
            captured["system"] = messages[0].content
            captured["user"] = messages[1].content
            return FakeResponse()

    monkeypatch.setattr(
        "fao_impact_monitor.agent.documentary_synthesizer.build_chat_model",
        lambda **kwargs: FakeModel(),
    )
    metric = Metric(
        name="Current biomass management and productive uses",
        description="How banana biomass is currently managed.",
        example="Each tonne generates four tonnes of residue.",
        unit="%",
    )
    result = DataResult(
        source="PeerReviewed",
        title="Pseudostem mulch",
        url="https://example.org/paper",
        citation="Pseudostem mulch (2022)",
        metadata={
            "content": "Farmers in Uganda return pseudostem to the field as mulch."
        },
    )
    text = asyncio.run(
        synthesize_documentary_answer(
            metric=metric,
            country_iso3="UGA",
            results=[result],
            guidance="Topic: banana bioeconomy. Do not limit the search to El Niño.",
        )
    )
    assert "Uganda" in text
    assert "El Niño" not in captured["system"]
    assert "Do not copy numbers" in captured["system"]
    assert "four tonnes" in captured["user"]
    assert "return pseudostem" in captured["user"]
    assert "El Niño" in captured["user"]


def test_focus_summary_names_the_ranked_countries_and_the_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str] = {}

    class FakeResponse:
        content = "India and Ecuador both report banana livelihoods [1][2]."

    class FakeModel:
        async def ainvoke(self, messages: list[Any]) -> FakeResponse:
            captured["system"] = messages[0].content
            captured["user"] = messages[1].content
            return FakeResponse()

    monkeypatch.setattr(
        "fao_impact_monitor.agent.documentary_synthesizer.build_chat_model",
        lambda **kwargs: FakeModel(),
    )
    metric = Metric(
        name="Importance for food security, livelihoods and national economies",
        description="How bananas matter for food security and livelihoods.",
        example="Exports support millions of livelihoods.",
    )
    results = [
        DataResult(
            source="FAO",
            title="India note",
            url="https://example.org/india",
            citation="India note",
            metadata={
                "dataset_name": "IND",
                "content": "Banana is a staple income crop in India.",
            },
        ),
        DataResult(
            source="PeerReviewed",
            title="Ecuador note",
            url="https://example.org/ecuador",
            citation="Ecuador note",
            metadata={
                "dataset_name": "ECU",
                "content": "Export bananas employ workers in Ecuador.",
            },
        ),
    ]
    text = asyncio.run(
        synthesize_documentary_answer(
            metric=metric,
            country_iso3="GLOBAL",
            results=results,
            guidance="Summarize the representative countries.",
            focus_countries=[("IND", "India"), ("ECU", "Ecuador"), ("BRA", "Brazil")],
            focus_year=2024,
            focus_metric="Banana production volume",
        )
    )
    assert "3 representative countries" in text
    assert "largest by Banana production volume in 2024" in text
    assert "No extract was retrieved for: Brazil." in text
    assert "Summarize the pattern" in captured["system"]
    assert "India (IND)" in captured["user"]
    assert "staple income crop in India" in captured["user"]
    assert "employ workers in Ecuador" in captured["user"]
