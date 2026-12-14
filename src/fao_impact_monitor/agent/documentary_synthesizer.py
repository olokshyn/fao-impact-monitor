"""Write a country answer from documentary evidence extracts."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from fao_impact_monitor.agent.researcher_agent import build_chat_model
from fao_impact_monitor.config import get_config
from fao_impact_monitor.data_source.data_source import DataResult
from fao_impact_monitor.metric.metric import Metric
from fao_impact_monitor.utils.country import is_global_scope, scope_label

logger = logging.getLogger(__name__)

_MAX_SOURCES = 8
_GLOBAL_MAX_SOURCES = 16
_FOCUS_SOURCES_PER_COUNTRY = 2
_MAX_EXCERPT_CHARS = 1_200
_GLOBAL_EXCERPT_CHARS = 700
_FOCUS_EXCERPT_CHARS = 600

_SYSTEM = """You write one section of an FAO evidence report.

Answer only from the numbered evidence extracts. The example shows the shape and depth of a good answer. Do not copy numbers, years, or country names from the example unless an extract states them.
Write for the named country. Keep each claim at the geographic resolution the extract supports. If an extract is global or about another country, say so instead of treating it as a national figure.
Every number you report must appear in an extract. Cite the extract immediately after the claim as [1] or [2].
Write two to five paragraphs of plain prose. No title, no bullet list, and no remark about being a model.
If the extracts do not answer the metric, say what is missing in one paragraph and do not fill the gap."""

_GLOBAL_SYSTEM = """You write one section of an FAO evidence report.

Answer only from the numbered evidence extracts. The example shows the shape and depth of a good answer. Do not copy numbers, years, or country names from the example unless an extract states them.
The extracts come from many countries. Use more than one country. Do not write the section as the story of a single country when other countries are present.
State the cross-country pattern. Where national figures can be compared, give the range and name the countries. Do not invent an average that the extracts do not support.
Every number you report must appear in an extract. Cite the extract immediately after the claim as [1] or [2].
Write two to five paragraphs of plain prose. No title, no bullet list, and no remark about being a model.
If the extracts do not answer the metric, say what is missing in one paragraph and do not fill the gap."""

_FOCUS_SYSTEM = """You write one section of an FAO evidence report.

Answer only from the numbered evidence extracts. The example shows the shape and depth of a good answer. Do not copy numbers, years, or country names from the example unless an extract states them.
The extracts cover the representative producing countries named in the request. Summarize the pattern across those countries. Name the country for every national figure.
Use every representative country that has an extract. Do not write the section as the story of a single country. Do not invent an average that the extracts do not support.
A separate note lists countries with no extract. Do not repeat that list.
Every number you report must appear in an extract. Cite the extract immediately after the claim as [1] or [2].
Write two to five paragraphs of plain prose. No title, no bullet list, and no remark about being a model.
If the extracts do not answer the metric, say what is missing in one paragraph and do not fill the gap."""

_GLOBAL_THEN_COUNTRIES_SYSTEM = """You write one section of an FAO evidence report.

Answer only from the numbered evidence extracts and the supplied global picture. The example shows the depth of a good answer. It does not set the shape. Do not copy numbers, years, or country names from the example unless an extract states them.
Open with how the global picture bears on this metric. If no global picture is supplied, start with the comparison. Do not add facts that are not in the global picture or the extracts. Do not reuse the global picture's citation numbers. Cite only the numbered extracts in this request, as [1] or [2].
Then compare the representative producing countries. State the common pattern, the exceptions, and the reason for the difference. A count such as "4 of 20 use method A" is allowed only when the extracts name those countries. Countries with no extract stay unknown. Do not assign them the other method. Do not invent an average.
Name the country for every national figure. Do not write the section as the story of a single country.
A separate note lists countries with no extract. Do not repeat that list.
Every number you report must appear in an extract or in the global picture.
Write three to seven paragraphs of plain prose. No title, no bullet list, and no remark about being a model.
If the extracts do not answer the metric, say what is missing in one paragraph and do not fill the gap."""

_EMERGING_RULE = (
    "Some extracts are peer-reviewed methods that may not yet be implemented. "
    "When an extract does not show that a method is already in use, say the "
    "method is not established practice."
)

_GLOBAL_PICTURE_SYSTEM = """You write the opening section of an FAO evidence report.

Answer only from the numbered evidence extracts. Do not copy numbers, years, or country names from the questions unless an extract states them.
Cover the questions in order. Keep each claim at the geographic resolution the extract supports. A finding about one country is not a global finding.
Every number you report must appear in an extract. Cite the extract immediately after the claim as [1] or [2].
Write plain prose in enough paragraphs to cover the questions. No title, no bullet list, and no remark about being a model.
If the extracts do not cover part of a question, say what is missing and do not fill the gap."""


def _excerpt(metadata: dict[str, Any], *, limit: int) -> str:
    content = metadata.get("content")
    if isinstance(content, str) and content.strip():
        text = content.strip()
    else:
        chunk_text = metadata.get("chunk_text")
        text = chunk_text.strip() if isinstance(chunk_text, str) else ""
    if len(text) > limit:
        return text[:limit].rstrip() + "…"
    return text


def _select_results(
    results: list[DataResult], *, global_scope: bool
) -> list[DataResult]:
    if not global_scope:
        return results[:_MAX_SOURCES]
    buckets: dict[str, list[DataResult]] = {}
    for result in results:
        buckets.setdefault(result.source, []).append(result)
    chosen: list[DataResult] = []
    while len(chosen) < _GLOBAL_MAX_SOURCES and any(buckets.values()):
        for source in list(buckets):
            bucket = buckets[source]
            if not bucket:
                continue
            chosen.append(bucket.pop(0))
            if len(chosen) >= _GLOBAL_MAX_SOURCES:
                break
    return chosen


def _dataset_iso3(result: DataResult) -> str | None:
    dataset = result.metadata.get("dataset_name")
    if isinstance(dataset, str) and dataset.strip():
        return dataset.strip().upper()
    return None


def _select_focus_results(
    results: list[DataResult],
    focus_countries: Sequence[tuple[str, str]],
) -> tuple[list[DataResult], list[str]]:
    """Keep up to two sources per representative country, in rank order."""
    by_country: dict[str, list[DataResult]] = {}
    for result in results:
        iso3 = _dataset_iso3(result)
        if iso3 is None:
            continue
        by_country.setdefault(iso3, []).append(result)
    chosen: list[DataResult] = []
    missing: list[str] = []
    for iso3, name in focus_countries:
        available = by_country.get(iso3.upper(), [])
        if not available:
            missing.append(name)
            continue
        seen_sources: set[str] = set()
        for result in available:
            if result.source in seen_sources:
                continue
            seen_sources.add(result.source)
            chosen.append(result)
            if len(seen_sources) >= _FOCUS_SOURCES_PER_COUNTRY:
                break
    return chosen, missing


def _evidence_block(results: list[DataResult], *, excerpt_limit: int) -> str:
    blocks: list[str] = []
    for index, result in enumerate(results, start=1):
        title = result.title or result.source
        url = result.url or ""
        dataset = result.metadata.get("dataset_name")
        country = f"Country dataset: {dataset}\n" if isinstance(dataset, str) else ""
        excerpt = _excerpt(result.metadata, limit=excerpt_limit)
        blocks.append(
            f"[{index}] {result.source}: {result.citation}\n"
            f"Title: {title}\n"
            f"{country}"
            f"URL: {url}\n"
            f"Extract:\n{excerpt or '(no extract text)'}"
        )
    return "\n\n".join(blocks)


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts).strip()
    return str(content).strip()


def _is_corpus_result(result: DataResult) -> bool:
    return result.metadata.get("corpus_search") is True


def _representative_preamble(
    *,
    focus_metric: str,
    focus_year: int | None,
    focus_countries: Sequence[tuple[str, str]],
) -> str:
    year = f" in {focus_year}" if focus_year is not None else ""
    return (
        f"This answer summarizes the {len(focus_countries)} representative "
        f"countries, selected as the largest by {focus_metric}{year}. "
        "The report lists those countries and the ranking that selected them."
    )


async def synthesize_documentary_answer(
    *,
    metric: Metric,
    country_iso3: str,
    results: list[DataResult],
    guidance: str,
    focus_countries: Sequence[tuple[str, str]] | None = None,
    focus_year: int | None = None,
    focus_metric: str = "",
    global_picture: str | None = None,
    comparison_instruction: str | None = None,
    emerging_methods: bool = False,
) -> str:
    """Return a cited prose answer, or a short gap note when nothing was retrieved.

    ``focus_countries`` is the ranked ``(iso3, name)`` set a global report must
    cover. Each entry needs its own extract, and the answer summarizes that set.
    ``comparison_instruction`` asks for the common pattern, the exceptions, and
    the reason for the difference, framed by ``global_picture``.
    """
    label = scope_label(country_iso3)
    focused = bool(focus_countries)
    global_scope = is_global_scope(country_iso3)
    if not results:
        if focused and focus_countries is not None:
            place = _representative_preamble(
                focus_metric=focus_metric or metric.name,
                focus_year=focus_year,
                focus_countries=focus_countries,
            )
            gap = ", ".join(name for _iso3, name in focus_countries)
            return (
                f"{place}\n\n"
                f"No evidence was retrieved for {metric.name}. "
                f"No extract was retrieved for: {gap}."
            )
        place = (
            "across all countries" if is_global_scope(country_iso3) else f"in {label}"
        )
        return (
            f"No evidence was retrieved for {metric.name} {place}. "
            "The configured sources returned no usable extracts."
        )
    missing_countries: list[str] = []
    instruction = (comparison_instruction or "").strip()
    comparison = bool(instruction)
    if focused and focus_countries is not None:
        corpus_results = [result for result in results if _is_corpus_result(result)]
        country_results = [
            result for result in results if not _is_corpus_result(result)
        ]
        selected, missing_countries = _select_focus_results(
            country_results, focus_countries
        )
        selected = corpus_results + selected
        if corpus_results and not country_results:
            missing_countries = []
        excerpt_limit = _FOCUS_EXCERPT_CHARS
        listed = ", ".join(f"{name} ({iso3})" for iso3, name in focus_countries)
        if comparison:
            scope_line = (
                "Scope: representative producing countries. "
                f"Compare these countries: {listed}. "
                f"{instruction}"
            )
            system = _GLOBAL_THEN_COUNTRIES_SYSTEM
            if emerging_methods:
                system = f"{system}\n{_EMERGING_RULE}"
        else:
            scope_line = (
                "Scope: representative producing countries. "
                f"Summarize these countries: {listed}."
            )
            system = _FOCUS_SYSTEM
    else:
        selected = _select_results(results, global_scope=global_scope)
        excerpt_limit = _GLOBAL_EXCERPT_CHARS if global_scope else _MAX_EXCERPT_CHARS
        if global_scope:
            scope_line = (
                "Scope: all countries. Each extract is one country's evidence. "
                "Describe the pattern across the countries that are present, "
                "and name the country for every national figure."
            )
        else:
            scope_line = f"Country: {label} ({country_iso3.upper()})"
        system = _GLOBAL_SYSTEM if global_scope else _SYSTEM
    example_label = (
        "Example of depth only, not the shape and not facts:"
        if comparison
        else "Example of answer shape, not facts:"
    )
    picture = (global_picture or "").strip()
    picture_block = (
        f"Global picture (background already written for this report):\n{picture}\n\n"
        if picture
        else ""
    )
    user = (
        f"{picture_block}"
        f"Topic and evidence rule:\n{guidance or '(none)'}\n\n"
        f"{scope_line}\n"
        f"Metric: {metric.name}\n"
        f"What to measure: {metric.description}\n"
        f"Unit: {metric.unit or '(none)'}\n"
        f"{example_label}\n{metric.example}\n\n"
        f"Evidence extracts:\n{_evidence_block(selected, excerpt_limit=excerpt_limit)}"
    )
    model = build_chat_model(llm_model=get_config().researcher.verifier_llm_model)
    response = await model.ainvoke(
        [SystemMessage(content=system), HumanMessage(content=user)]
    )
    text = _message_text(response.content)
    if not text:
        raise ValueError(f"Empty documentary synthesis for {metric.name}")
    logger.info(
        "Documentary synthesis metric=%r country=%s chars=%s sources=%s",
        metric.name,
        country_iso3.upper(),
        len(text),
        len(selected),
    )
    if focused and focus_countries is not None:
        preamble = _representative_preamble(
            focus_metric=focus_metric or metric.name,
            focus_year=focus_year,
            focus_countries=focus_countries,
        )
        note = ""
        if missing_countries:
            note = f"\n\nNo extract was retrieved for: {', '.join(missing_countries)}."
        return f"{preamble}\n\n{text}{note}"
    return text


async def synthesize_global_picture(
    *,
    questions: Sequence[str],
    results: list[DataResult],
) -> str:
    """Write the worldwide methods, challenges, and method-assessment section."""
    cleaned = [question.strip() for question in questions if question.strip()]
    if not cleaned:
        raise ValueError("global picture needs at least one question")
    if not results:
        return (
            "No evidence was retrieved for global banana valorization methods, "
            "challenges, or the efficiency of those methods."
        )
    numbered = "\n".join(
        f"{index}. {question}" for index, question in enumerate(cleaned, start=1)
    )
    user = (
        f"Questions:\n{numbered}\n\n"
        "Evidence extracts:\n"
        f"{_evidence_block(results, excerpt_limit=_GLOBAL_EXCERPT_CHARS)}"
    )
    model = build_chat_model(llm_model=get_config().researcher.verifier_llm_model)
    response = await model.ainvoke(
        [SystemMessage(content=_GLOBAL_PICTURE_SYSTEM), HumanMessage(content=user)]
    )
    text = _message_text(response.content)
    if not text:
        raise ValueError("Empty global picture synthesis")
    logger.info(
        "Global picture synthesis chars=%s sources=%s",
        len(text),
        len(results),
    )
    return text
