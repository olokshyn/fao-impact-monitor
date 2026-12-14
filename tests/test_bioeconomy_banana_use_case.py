from pathlib import Path

from fao_impact_monitor.data_source import get_data_source
from fao_impact_monitor.data_source.data_source import DataResult
from fao_impact_monitor.metric import Metric
from fao_impact_monitor.research_report import (
    format_documentary_result,
    load_representative_country_spec,
    load_research_approach,
    metric_path,
    representative_metric,
)

_USE_CASE = Path("use-cases/bioeconomy-banana.json")


def test_banana_research_approach_starts_global_then_compares_countries() -> None:
    approach = load_research_approach(_USE_CASE)
    assert approach is not None
    assert len(approach.global_questions) == 2
    assert "challenges" in approach.global_questions[0].casefold()
    assert "efficiency" in approach.global_questions[1].casefold()
    assert "exceptions" in approach.country_comparison.casefold()
    assert "not yet implemented" in approach.emerging_methods.casefold()
    assert load_research_approach(Path("use-cases/el-nino.json")) is None


def test_banana_global_report_ranks_production_volume() -> None:
    spec = load_representative_country_spec(_USE_CASE)
    assert spec is not None
    assert spec.n == 20
    metric = representative_metric(Metric.from_use_case(_USE_CASE), spec)
    assert metric.name == "Banana production volume"
    assert metric_path(metric) == "faostat"


def test_bioeconomy_banana_loads_forty_metrics() -> None:
    metrics = Metric.from_use_case(_USE_CASE)
    assert len(metrics) == 40

    production = next(
        metric for metric in metrics if metric.name == "Banana production volume"
    )
    countries = next(
        metric for metric in metrics if metric.name == "Main banana-producing countries"
    )
    for metric in (production, countries):
        assert metric_path(metric) == "faostat"
        assert len(metric.data_sources) == 1
        source = metric.data_sources[0]
        dumped = source.model_dump()
        assert dumped["source"] == "FAOSTAT"
        assert dumped["item_code"] == "486"
        assert dumped["element_code"] == "5510"
        assert dumped["exclusive"] is True

    precedent = next(
        metric for metric in metrics if metric.name == "FAO implementation precedent"
    )
    assert metric_path(precedent) == "documentary"
    assert [source.source for source in precedent.data_sources] == ["FAO"]

    importance = next(
        metric
        for metric in metrics
        if metric.name
        == "Importance for food security, livelihoods and national economies"
    )
    assert metric_path(importance) == "documentary"
    assert "InternationalOrganization" in [
        source.source for source in importance.data_sources
    ]

    synthesis = next(metric for metric in metrics if metric.name == "Pathway family")
    assert synthesis.data_sources == []
    assert metric_path(synthesis) == "researcher"


def test_documentary_sources_are_registered() -> None:
    for name in ("FAO", "PeerReviewed", "GovernmentReport"):
        assert get_data_source(name).source == name


def test_format_documentary_result_names_skipped_sources() -> None:
    result = DataResult(
        source="FAO",
        title="Banana market review",
        url="https://openknowledge.fao.org/banana",
        citation="Banana market review (2024), p. 3. https://openknowledge.fao.org/banana",
        metadata={"content": "Exports reached 20 million tonnes."},
    )
    body, references = format_documentary_result(
        [result],
        skipped_sources=["InternationalOrganization", "InternationalOrganization"],
    )
    assert "Exports reached 20 million tonnes." in body
    assert "InternationalOrganization" in body
    assert body.count("InternationalOrganization") == 1
    assert references == [
        "[Banana market review](https://openknowledge.fao.org/banana)"
    ]
