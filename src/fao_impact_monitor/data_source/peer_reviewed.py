"""Peer-reviewed literature retrieval from the ESS pgvector store."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import ssl
from collections.abc import Sequence
from typing import Any

import asyncpg  # type: ignore[import-untyped]
import litellm

from fao_impact_monitor.data_source.data_source import DataResult, DataSource
from fao_impact_monitor.data_source.data_source_config import DataSourceConfig
from fao_impact_monitor.data_source.pgvector_config import (
    PgVectorConfig,
    load_pgvector_config,
)
from fao_impact_monitor.metric.metric import Metric
from fao_impact_monitor.utils.country import is_global_scope, scope_label

logger = logging.getLogger(__name__)

_LITERATURE_SRC_TYPE = "literature"

# Nearest-neighbor dedupe: the same chunk_text can be stored under several
# source keys. DISTINCT ON keeps the closest copy, then LIMIT applies.
_LITERATURE_SQL = """
SELECT source_key, chunk_text, metadata FROM (
  SELECT DISTINCT ON (chunk_text) source_key, chunk_text, metadata,
         embedding <=> $2::vector AS distance
  FROM ess_evidence_chunks
  WHERE dataset_name = $1 AND src_type = $4
  ORDER BY chunk_text, embedding <=> $2::vector ASC
) deduped ORDER BY distance LIMIT $3
""".strip()

# One closest subject match per country, then the closest countries first.
# A plain nearest-neighbor list collapses onto whichever country has the
# most similar documents.
_GLOBAL_LITERATURE_SQL = """
SELECT dataset_name, source_key, chunk_text, metadata FROM (
  SELECT DISTINCT ON (dataset_name)
         dataset_name, source_key, chunk_text, metadata,
         embedding <=> $1::vector AS distance
  FROM ess_evidence_chunks
  WHERE src_type = $3
    AND chunk_text ILIKE $4
  ORDER BY dataset_name, embedding <=> $1::vector ASC
) per_country
ORDER BY distance
LIMIT $2
""".strip()

# One closest chunk per named country. The subject pattern is optional so a
# country with no subject hit can still contribute its nearest chunk.
_FOCUS_LITERATURE_SQL = """
SELECT dataset_name, source_key, chunk_text, metadata FROM (
  SELECT DISTINCT ON (dataset_name)
         dataset_name, source_key, chunk_text, metadata,
         embedding <=> $1::vector AS distance
  FROM ess_evidence_chunks
  WHERE src_type = $2
    AND dataset_name = ANY($3::text[])
    AND ($4 = '' OR chunk_text ILIKE $4)
  ORDER BY dataset_name, embedding <=> $1::vector ASC
) per_country
ORDER BY distance
""".strip()

# Nearest chunks across the whole corpus. One chunk per country would hide a
# worldwide review or a laboratory paper that is not filed under a producer.
_CORPUS_SQL = """
SELECT dataset_name, source_key, chunk_text, metadata FROM (
  SELECT DISTINCT ON (chunk_text)
         dataset_name, source_key, chunk_text, metadata,
         embedding <=> $1::vector AS distance
  FROM ess_evidence_chunks
  WHERE src_type = $3
    AND ($4 = '' OR chunk_text ILIKE $4)
  ORDER BY chunk_text, embedding <=> $1::vector ASC
) deduped
ORDER BY distance
LIMIT $2
""".strip()

CORPUS_TOP_K = 8

_MATCH_STOP = frozenset(
    {
        "about",
        "across",
        "average",
        "biomass",
        "chain",
        "countries",
        "country",
        "evidence",
        "global",
        "importance",
        "livelihoods",
        "national",
        "production",
        "reporting",
        "security",
        "value",
        "world",
    }
)

_pool: asyncpg.Pool | None = None
_pool_lock = asyncio.Lock()


class PeerReviewedDataSourceConfig(DataSourceConfig):
    scope: str | None = None
    top_k: int = 30


def global_subject_term(query: str) -> str:
    """Word the global search must find in each country's chunks.

    A query that mentions bananas uses that subject. Otherwise the most
    repeated content word is used, so one country's nearest documents cannot
    crowd out the rest.
    """
    folded = query.casefold()
    if "banana" in folded or "banano" in folded:
        return "banana"
    counts: dict[str, int] = {}
    for word in re.findall(r"[A-Za-z]{4,}", query):
        token = word.casefold()
        if token.endswith("s") and len(token) > 4:
            token = token[:-1]
        if token in _MATCH_STOP:
            continue
        counts[token] = counts.get(token, 0) + 1
    if not counts:
        return ""
    return max(counts, key=lambda token: (counts[token], len(token)))


def build_literature_query(
    *,
    name: str,
    description: str,
    scope: str | None,
    country_name: str,
) -> str:
    """One embedding query from the metric, optional scope, and country."""
    parts = [name.strip(), description.strip()]
    if scope is not None and scope.strip():
        parts.append(scope.strip())
    parts.append(country_name.strip())
    return "\n".join(part for part in parts if part)


def ssl_context_for_mode(sslmode: str) -> ssl.SSLContext | None:
    """TLS context for DB_SSLMODE, or None when SSL is disabled."""
    mode = sslmode.strip().lower()
    if mode == "disable":
        return None
    if mode not in {"require", "verify-ca", "verify-full"}:
        raise ValueError(
            "DB_SSLMODE must be disable, require, verify-ca, or verify-full"
        )
    context = ssl.create_default_context()
    # Python 3.13+ enables VERIFY_X509_STRICT, which rejects some Cloud SQL CAs.
    context.verify_flags &= ~ssl.VERIFY_X509_STRICT
    if mode == "require":
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context
    context.check_hostname = mode == "verify-full"
    context.verify_mode = ssl.CERT_REQUIRED
    return context


def _vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(str(value) for value in embedding) + "]"


def _nonblank(value: Any) -> str | None:
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    return text or None


def _decode_metadata(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        raw = json.loads(raw)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError("literature chunk metadata must be a JSON object")
    return raw


def _row_to_data_result(row: Any, *, source: str) -> DataResult:
    decoded = _decode_metadata(row["metadata"])
    source_key_raw = row["source_key"]
    source_key = "" if source_key_raw is None else str(source_key_raw)
    title = _nonblank(decoded.get("title"))
    url = _nonblank(decoded.get("url"))
    short_cite = _nonblank(decoded.get("short_cite_as"))
    citation_text = _nonblank(decoded.get("citation"))
    citation = short_cite or citation_text or title or source_key
    metadata = dict(decoded)
    metadata["chunk_text"] = row["chunk_text"]
    metadata["source_key"] = source_key
    dataset_name = row.get("dataset_name")
    if dataset_name:
        metadata["dataset_name"] = str(dataset_name)
    return DataResult(
        source=source,
        title=title,
        url=url,
        citation=citation,
        metadata=metadata,
    )


async def embed_query(query: str, config: PgVectorConfig) -> list[float]:
    """Embed one literature query. Tests monkeypatch this."""
    kwargs: dict[str, Any] = {
        "model": config.embedding_model,
        "input": [query],
        "dimensions": config.embedding_dimensions,
    }
    api_key = config.embedding_api_key.get_secret_value()
    if not api_key:
        from fao_impact_monitor.config import get_config

        api_key = get_config().gemini.api_key.get_secret_value()
    if api_key:
        kwargs["api_key"] = api_key
    response = await litellm.aembedding(**kwargs)
    if not response.data:
        raise RuntimeError("Embedding API returned no vectors")
    item: Any = response.data[0]
    raw = item["embedding"] if isinstance(item, dict) else item.embedding
    if not isinstance(raw, list):
        raise TypeError("Embedding API returned a non-list vector")
    return [float(value) for value in raw]


async def get_pool(config: PgVectorConfig) -> asyncpg.Pool:
    """Return the process-wide pgvector pool, creating it on first use."""
    global _pool
    if _pool is not None:
        return _pool
    async with _pool_lock:
        if _pool is None:
            ssl_context = ssl_context_for_mode(config.db_sslmode)
            logger.info(
                "Creating pgvector pool host=%s db=%s",
                config.db_host,
                config.db_name,
            )
            _pool = await asyncpg.create_pool(
                host=config.db_host,
                port=config.db_port,
                database=config.db_name,
                user=config.db_username,
                password=config.db_password.get_secret_value(),
                min_size=1,
                max_size=10,
                ssl=ssl_context if ssl_context is not None else False,
            )
        if _pool is None:
            raise RuntimeError("pgvector pool was not created")
        return _pool


async def _fetch_focus_rows(
    connection: Any,
    *,
    vector: str,
    src_type: str,
    dataset_names: Sequence[str],
    pattern: str,
) -> list[Any]:
    if not dataset_names:
        return []
    return list(
        await connection.fetch(
            _FOCUS_LITERATURE_SQL,
            vector,
            src_type,
            list(dataset_names),
            pattern,
        )
    )


async def search_evidence_chunks(
    *,
    query: str,
    dataset_name: str | None,
    src_type: str,
    top_k: int,
    source: str,
    dataset_names: Sequence[str] | None = None,
) -> list[DataResult]:
    """Nearest chunks for one country, every country, or a named country set.

    ``dataset_names`` asks for one chunk from each listed country. A subject
    match is preferred. Countries with no subject match fall back to their
    nearest chunk so the set is not silently dropped.
    """
    settings = load_pgvector_config()
    embedding = await embed_query(query, settings)
    vector = _vector_literal(embedding)
    pool = await get_pool(settings)
    async with pool.acquire() as connection:
        if dataset_names is not None:
            names = list(dict.fromkeys(name.upper() for name in dataset_names))
            subject = global_subject_term(query)
            pattern = f"%{subject}%" if subject else ""
            rows = await _fetch_focus_rows(
                connection,
                vector=vector,
                src_type=src_type,
                dataset_names=names,
                pattern=pattern,
            )
            if pattern:
                found = {
                    str(row["dataset_name"]).upper()
                    for row in rows
                    if row["dataset_name"]
                }
                missing = [name for name in names if name not in found]
                if missing:
                    rows.extend(
                        await _fetch_focus_rows(
                            connection,
                            vector=vector,
                            src_type=src_type,
                            dataset_names=missing,
                            pattern="",
                        )
                    )
        elif dataset_name is None:
            subject = global_subject_term(query)
            rows = await connection.fetch(
                _GLOBAL_LITERATURE_SQL,
                vector,
                top_k,
                src_type,
                f"%{subject}%",
            )
        else:
            rows = await connection.fetch(
                _LITERATURE_SQL,
                dataset_name,
                vector,
                top_k,
                src_type,
            )
    return [_row_to_data_result(row, source=source) for row in rows]


async def search_corpus_chunks(
    *,
    query: str,
    src_type: str,
    top_k: int,
    source: str,
) -> list[DataResult]:
    """Nearest chunks across the corpus, not one chunk per country.

    Results are marked ``corpus_search`` so a later country cap can keep them.
    """
    settings = load_pgvector_config()
    embedding = await embed_query(query, settings)
    vector = _vector_literal(embedding)
    subject = global_subject_term(query)
    pattern = f"%{subject}%" if subject else ""
    pool = await get_pool(settings)
    async with pool.acquire() as connection:
        rows = await connection.fetch(
            _CORPUS_SQL,
            vector,
            top_k,
            src_type,
            pattern,
        )
    results = [_row_to_data_result(row, source=source) for row in rows]
    for result in results:
        result.metadata["corpus_search"] = True
    return results


class PeerReviewed(DataSource):
    source: str = "PeerReviewed"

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
        del year_start, year_end
        config = PeerReviewedDataSourceConfig.model_validate(
            data_source_config.model_dump()
        )
        question = corpus_question.strip() if corpus_question else ""
        if question:
            query = build_literature_query(
                name=metric.name,
                description=f"{metric.description} {question}".strip(),
                scope=config.scope,
                country_name="worldwide",
            )
            top_k = min(config.top_k, CORPUS_TOP_K)
            results = await search_corpus_chunks(
                query=query,
                src_type=_LITERATURE_SRC_TYPE,
                top_k=top_k,
                source=self.source,
            )
            logger.info(
                "PeerReviewed corpus: top_k=%s returned %s chunk(s)",
                top_k,
                len(results),
            )
            return results
        names = [code.upper() for code in focus_iso3] if focus_iso3 else None
        dataset_name = (
            None
            if names is not None or is_global_scope(country_iso3)
            else country_iso3.upper()
        )
        country_name = (
            "representative producing countries"
            if names is not None
            else scope_label(country_iso3)
        )
        query = build_literature_query(
            name=metric.name,
            description=metric.description,
            scope=config.scope,
            country_name=country_name,
        )
        results = await search_evidence_chunks(
            query=query,
            dataset_name=dataset_name,
            src_type=_LITERATURE_SRC_TYPE,
            top_k=config.top_k,
            source=self.source,
            dataset_names=names,
        )
        logger.info(
            "PeerReviewed: dataset=%s focus=%s top_k=%s returned %s chunk(s)",
            dataset_name,
            names,
            config.top_k,
            len(results),
        )
        return results
