from typing import TYPE_CHECKING, Any

from .data_source import DataResult, DataSource, get_data_source
from .data_source_config import DataSourceConfig

if TYPE_CHECKING:
    from .desinventar import (
        DesInventar,
        DesInventarDataResult,
        DesInventarDataSourceConfig,
    )
    from .emdat import EMDAT, EmDatDataResult, EmDatDataSourceConfig
    from .fao import FAO, FAODataSourceConfig
    from .fao_repository import (
        FaoRepository,
        FaoRepositoryDataResult,
        FaoRepositoryDataSourceConfig,
    )
    from .faostat import FAOSTAT, FAOSTATDataResult, FAOSTATDataSourceConfig
    from .government_report import GovernmentReport, GovernmentReportDataSourceConfig
    from .peer_reviewed import PeerReviewed, PeerReviewedDataSourceConfig
    from .tellus import TellusDataSource
    from .world_bank import WorldBank, WorldBankDataResult, WorldBankDataSourceConfig

__all__ = [
    "EMDAT",
    "FAO",
    "FAOSTAT",
    "DataResult",
    "DataSource",
    "DataSourceConfig",
    "DesInventar",
    "DesInventarDataResult",
    "DesInventarDataSourceConfig",
    "EmDatDataResult",
    "EmDatDataSourceConfig",
    "FAODataSourceConfig",
    "FAOSTATDataResult",
    "FAOSTATDataSourceConfig",
    "FaoRepository",
    "FaoRepositoryDataResult",
    "FaoRepositoryDataSourceConfig",
    "GovernmentReport",
    "GovernmentReportDataSourceConfig",
    "PeerReviewed",
    "PeerReviewedDataSourceConfig",
    "TellusDataSource",
    "WorldBank",
    "WorldBankDataResult",
    "WorldBankDataSourceConfig",
    "get_data_source",
]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "DesInventar": (".desinventar", "DesInventar"),
    "DesInventarDataResult": (".desinventar", "DesInventarDataResult"),
    "DesInventarDataSourceConfig": (".desinventar", "DesInventarDataSourceConfig"),
    "EMDAT": (".emdat", "EMDAT"),
    "EmDatDataResult": (".emdat", "EmDatDataResult"),
    "EmDatDataSourceConfig": (".emdat", "EmDatDataSourceConfig"),
    "FaoRepository": (".fao_repository", "FaoRepository"),
    "FaoRepositoryDataResult": (".fao_repository", "FaoRepositoryDataResult"),
    "FaoRepositoryDataSourceConfig": (
        ".fao_repository",
        "FaoRepositoryDataSourceConfig",
    ),
    "FAO": (".fao", "FAO"),
    "FAODataSourceConfig": (".fao", "FAODataSourceConfig"),
    "FAOSTAT": (".faostat", "FAOSTAT"),
    "FAOSTATDataResult": (".faostat", "FAOSTATDataResult"),
    "FAOSTATDataSourceConfig": (".faostat", "FAOSTATDataSourceConfig"),
    "GovernmentReport": (".government_report", "GovernmentReport"),
    "GovernmentReportDataSourceConfig": (
        ".government_report",
        "GovernmentReportDataSourceConfig",
    ),
    "PeerReviewed": (".peer_reviewed", "PeerReviewed"),
    "PeerReviewedDataSourceConfig": (
        ".peer_reviewed",
        "PeerReviewedDataSourceConfig",
    ),
    "TellusDataSource": (".tellus", "TellusDataSource"),
    "WorldBank": (".world_bank", "WorldBank"),
    "WorldBankDataResult": (".world_bank", "WorldBankDataResult"),
    "WorldBankDataSourceConfig": (".world_bank", "WorldBankDataSourceConfig"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
