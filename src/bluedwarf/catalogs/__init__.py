"""Catalog query adapters for Virtual Observatory (TAP/ADQL) and public archives."""

from bluedwarf.catalogs.crossmatch import crossmatch_sky
from bluedwarf.catalogs.gaia import (
    ALLWISE_XMATCH_RELEASES,
    CORE_GAIA_COLUMNS,
    SUPPORTED_GAIA_RELEASES,
    GaiaCatalog,
    build_gaia_allwise_adql,
    build_gaia_cone_adql,
)
from bluedwarf.catalogs.tap import (
    DEFAULT_CACHE_DIR,
    TAP_ENDPOINTS,
    TapClient,
    TapEndpoint,
    astropy_table_to_polars,
    cache_path_for_query,
    resolve_endpoint,
)
from bluedwarf.catalogs.wise import (
    ALLWISE_COLUMNS,
    ALLWISE_TABLE,
    CATWISE_COLUMNS,
    CATWISE_TABLE,
    WiseCatalog,
    build_allwise_cone_adql,
    build_catwise_cone_adql,
)

__all__ = [
    "ALLWISE_COLUMNS",
    "ALLWISE_TABLE",
    "ALLWISE_XMATCH_RELEASES",
    "CATWISE_COLUMNS",
    "CATWISE_TABLE",
    "CORE_GAIA_COLUMNS",
    "DEFAULT_CACHE_DIR",
    "SUPPORTED_GAIA_RELEASES",
    "TAP_ENDPOINTS",
    "GaiaCatalog",
    "TapClient",
    "TapEndpoint",
    "WiseCatalog",
    "astropy_table_to_polars",
    "build_allwise_cone_adql",
    "build_catwise_cone_adql",
    "build_gaia_allwise_adql",
    "build_gaia_cone_adql",
    "cache_path_for_query",
    "crossmatch_sky",
    "resolve_endpoint",
]
