"""Unit tests for the PeerReviewed literature data source."""

from __future__ import annotations

import asyncio
import json
import ssl
from contextlib import asynccontextmanager
from typing import Any

import pytest

from fao_impact_monitor.data_source.data_source import _DATA_SOURCE_CLS_REGISTRY
from fao_impact_monitor.data_source.data_source_config import DataSourceConfig
from fao_impact_monitor.data_source.peer_reviewed import (
    CORPUS_TOP_K,
    PeerReviewed,
    ssl_context_for_mode,
)
from fao_impact_monitor.data_source.pgvector_config import (
    PgVectorConfig,
    load_pgvector_config,
)
from fao_impact_monitor.metric import Metric
from fao_impact_monitor.utils.country import iso3_to_country_name


class _Conn:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append((sql, args))
        return self.rows


class _Pool:
    def __init__(self, conn: _Conn) -> None:
        self.conn = conn

    def acquire(self) -> Any:
        conn = self.conn

        @asynccontextmanager
        async def _context() -> Any:
            yield conn

        return _context()


@pytest.fixture(autouse=True)
def _pgvector_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DB_HOST", "127.0.0.1")
    monkeypatch.setenv("DB_PORT", "5432")
    monkeypatch.setenv("DB_NAME", "ess")
    monkeypatch.setenv("DB_USERNAME", "ess")
    monkeypatch.setenv("DB_PASSWORD", "secret")
    monkeypatch.setenv("DB_SSLMODE", "disable")
    monkeypatch.setenv("EMBEDDING_MODEL", "gemini/gemini-embedding-2")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "3072")
    monkeypatch.setenv("EMBEDDING_API_KEY", "")


def _metric() -> Metric:
    return Metric(
        name="Banana production volume",
        description="National banana production volume and its historical trend.",
        example="Example finding",
        unit="t",
    )


class _ScriptedConn(_Conn):
    def __init__(self, responses: list[list[dict[str, Any]]]) -> None:
        super().__init__([])
        self._responses = responses

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append((sql, args))
        if not self._responses:
            return []
        return self._responses.pop(0)


def _run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rows: list[dict[str, Any]],
    country_iso3: str = "ken",
    scope: str | None = "value-chain literature",
    top_k: int | None = None,
    focus_iso3: list[str] | None = None,
    responses: list[list[dict[str, Any]]] | None = None,
    corpus_question: str | None = None,
) -> tuple[list[Any], _Conn, str]:
    conn: _Conn = _ScriptedConn(responses) if responses is not None else _Conn(rows)
    queries: list[str] = []

    async def fake_embed(query: str, config: PgVectorConfig) -> list[float]:
        del config
        queries.append(query)
        return [1.0, 2.0]

    async def fake_get_pool(config: PgVectorConfig) -> _Pool:
        del config
        return _Pool(conn)

    monkeypatch.setattr(
        "fao_impact_monitor.data_source.peer_reviewed.embed_query",
        fake_embed,
    )
    monkeypatch.setattr(
        "fao_impact_monitor.data_source.peer_reviewed.get_pool",
        fake_get_pool,
    )

    payload: dict[str, Any] = {"source": "PeerReviewed"}
    if scope is not None:
        payload["scope"] = scope
    if top_k is not None:
        payload["top_k"] = top_k
    config = DataSourceConfig.model_validate(payload)
    results = asyncio.run(
        PeerReviewed().get_data(
            _metric(),
            config,
            country_iso3,
            year_start=2001,
            year_end=2020,
            focus_iso3=focus_iso3,
            corpus_question=corpus_question,
        )
    )
    assert queries, "embed_query was not called"
    return results, conn, queries[0]


def test_import_registers_peer_reviewed() -> None:
    assert _DATA_SOURCE_CLS_REGISTRY["PeerReviewed"] is PeerReviewed


def test_get_data_queries_literature_for_uppercased_iso3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, conn, query = _run(monkeypatch, rows=[])

    assert results == []
    assert len(conn.calls) == 1
    sql, args = conn.calls[0]
    assert "src_type" in sql
    assert "ess_evidence_chunks" in sql
    assert args == ("KEN", "[1.0,2.0]", 30, "literature")
    assert "Banana production volume" in query
    assert "historical trend" in query
    assert "value-chain literature" in query
    assert iso3_to_country_name("KEN") in query
    assert all(arg not in {2001, 2020} for arg in args)


def test_row_metadata_prefers_short_cite_as(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = {
        "title": "Banana yields",
        "url": "https://example.test/banana",
        "short_cite_as": "Smith et al. 2024",
        "citation": "Smith, A. (2024). Banana yields.",
    }
    results, _, _ = _run(
        monkeypatch,
        rows=[
            {
                "source_key": "lit:banana",
                "chunk_text": "Yields rose in export zones.",
                "metadata": json.dumps(metadata),
            }
        ],
    )

    assert len(results) == 1
    result = results[0]
    assert result.source == "PeerReviewed"
    assert result.title == "Banana yields"
    assert result.url == "https://example.test/banana"
    assert result.citation == "Smith et al. 2024"
    assert result.metadata["chunk_text"] == "Yields rose in export zones."
    assert result.metadata["source_key"] == "lit:banana"


def test_citation_falls_back_when_short_cite_as_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, _, query = _run(
        monkeypatch,
        rows=[
            {
                "source_key": "lit:doe",
                "chunk_text": "Exports fell.",
                "metadata": {
                    "title": "Trade note",
                    "url": " ",
                    "citation": "Doe 2020",
                },
            }
        ],
        scope=None,
    )

    result = results[0]
    assert result.citation == "Doe 2020"
    assert result.title == "Trade note"
    assert result.url is None
    assert result.metadata["chunk_text"] == "Exports fell."
    assert "value-chain literature" not in query
    assert iso3_to_country_name("KEN") in query


def test_global_scope_searches_every_country_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, conn, query = _run(monkeypatch, rows=[], country_iso3="GLOBAL")

    sql, args = conn.calls[0]
    assert "DISTINCT ON (dataset_name)" in sql
    assert "dataset_name = $1" not in sql
    assert args == ("[1.0,2.0]", 30, "literature", "%banana%")
    assert "all countries" in query


def test_focus_countries_search_each_named_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    india = {
        "dataset_name": "IND",
        "source_key": "india",
        "chunk_text": "India grows banana.",
        "metadata": {},
    }
    _, conn, query = _run(
        monkeypatch,
        rows=[],
        country_iso3="GLOBAL",
        focus_iso3=["ind", "ecu"],
        responses=[[india], []],
    )

    assert len(conn.calls) == 2
    first_sql, first_args = conn.calls[0]
    second_sql, second_args = conn.calls[1]
    assert "dataset_name = ANY" in first_sql
    assert "dataset_name = ANY" in second_sql
    assert first_args[2] == ["IND", "ECU"]
    assert first_args[3] == "%banana%"
    assert second_args[2] == ["ECU"]
    assert second_args[3] == ""
    assert "representative producing countries" in query


def test_corpus_question_is_nearest_neighbor_across_the_corpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, conn, query = _run(
        monkeypatch,
        rows=[
            {
                "dataset_name": "UGA",
                "source_key": "lab",
                "chunk_text": "A laboratory fermentation route.",
                "metadata": {"title": "Lab route"},
            }
        ],
        country_iso3="GLOBAL",
        focus_iso3=["IND", "ECU"],
        corpus_question="methods not yet implemented in practice",
    )

    assert len(conn.calls) == 1
    sql, args = conn.calls[0]
    assert "DISTINCT ON (chunk_text)" in sql
    assert "DISTINCT ON (dataset_name)" not in sql
    assert "dataset_name = ANY" not in sql
    assert "ORDER BY distance" in sql
    assert args == ("[1.0,2.0]", CORPUS_TOP_K, "literature", "%banana%")
    assert "not yet implemented" in query
    assert "worldwide" in query
    assert results[0].metadata["corpus_search"] is True
    assert results[0].title == "Lab route"


def test_corpus_question_respects_a_smaller_top_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, conn, _ = _run(
        monkeypatch,
        rows=[],
        country_iso3="GLOBAL",
        corpus_question="methods not yet implemented in practice",
        top_k=3,
    )

    _, args = conn.calls[0]
    assert args[1] == 3


def test_top_k_from_config_is_the_limit_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, conn, _ = _run(monkeypatch, rows=[], top_k=7)

    assert len(conn.calls) == 1
    _, args = conn.calls[0]
    assert args[2] == 7


def test_pgvector_config_reads_unprefixed_env_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DB_HOST", "pg.internal")
    monkeypatch.setenv("DB_PORT", "5433")
    monkeypatch.setenv("DB_NAME", "evidence")
    monkeypatch.setenv("DB_USERNAME", "reader")
    monkeypatch.setenv("DB_PASSWORD", "pw")
    monkeypatch.setenv("DB_SSLMODE", "verify-full")
    monkeypatch.setenv("EMBEDDING_MODEL", "gemini/custom-embed")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1536")
    monkeypatch.setenv("EMBEDDING_API_KEY", "abc")

    config = load_pgvector_config()

    assert config.db_host == "pg.internal"
    assert config.db_port == 5433
    assert config.db_name == "evidence"
    assert config.db_username == "reader"
    assert config.db_password.get_secret_value() == "pw"
    assert config.db_sslmode == "verify-full"
    assert config.embedding_model == "gemini/custom-embed"
    assert config.embedding_dimensions == 1536
    assert config.embedding_api_key.get_secret_value() == "abc"


def test_pgvector_config_reads_postgres_env_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "DB_HOST",
        "DB_PORT",
        "DB_NAME",
        "DB_USERNAME",
        "DB_PASSWORD",
        "DB_SSLMODE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("POSTGRES_HOST", "pg.example")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("POSTGRES_DB", "evidence")
    monkeypatch.setenv("POSTGRES_USERNAME", "reader")
    monkeypatch.setenv("POSTGRES_PASSWORD", "pw")
    monkeypatch.setenv("POSTGRES_SSLMODE", "require")

    config = load_pgvector_config()

    assert config.db_host == "pg.example"
    assert config.db_port == 5433
    assert config.db_name == "evidence"
    assert config.db_username == "reader"
    assert config.db_password.get_secret_value() == "pw"
    assert config.db_sslmode == "require"


def test_remote_host_uses_tls_when_sslmode_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DB_HOST", "pg.example")
    monkeypatch.delenv("DB_SSLMODE", raising=False)
    monkeypatch.delenv("POSTGRES_SSLMODE", raising=False)

    config = load_pgvector_config()

    assert config.db_sslmode == "require"


def test_pgvector_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DB_PORT",
        "DB_SSLMODE",
        "EMBEDDING_MODEL",
        "EMBEDDING_DIMENSIONS",
        "EMBEDDING_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    config = load_pgvector_config()

    assert config.db_port == 5432
    assert config.db_sslmode == "disable"
    assert config.embedding_model == "gemini/gemini-embedding-2"
    assert config.embedding_dimensions == 3072
    assert config.embedding_api_key.get_secret_value() == ""


def test_ssl_disable_returns_no_context() -> None:
    assert ssl_context_for_mode("disable") is None
    assert ssl_context_for_mode(" DISABLE ") is None


def test_ssl_require_uses_tls_without_certificate_checks() -> None:
    context = ssl_context_for_mode("require")
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_NONE
    assert context.check_hostname is False


def test_ssl_verify_ca_checks_certificate_only() -> None:
    context = ssl_context_for_mode("verify-ca")
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is False


def test_ssl_verify_full_checks_hostname() -> None:
    context = ssl_context_for_mode("verify-full")
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True


def test_ssl_unknown_mode_raises() -> None:
    with pytest.raises(ValueError, match="DB_SSLMODE"):
        ssl_context_for_mode("allow")
