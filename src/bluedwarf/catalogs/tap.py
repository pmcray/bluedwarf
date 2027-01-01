"""Generic IVOA TAP (Table Access Protocol) client with retries and Parquet caching."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyvo
import requests
from astropy.table import Table
from pyvo.dal.exceptions import DALFormatError, DALServiceError

DEFAULT_CACHE_DIR = Path("data/cache/tap")
TRANSIENT_HTTP_CODES = (429, 500, 502, 503, 504)
_HTTP_CODE_RE = re.compile(r"\b(429|500|502|503|504)\b")


@dataclass(frozen=True, slots=True)
class TapEndpoint:
    """Metadata for a public IVOA TAP service."""

    name: str
    url: str
    description: str


TAP_ENDPOINTS: dict[str, TapEndpoint] = {
    "gaia": TapEndpoint(
        name="gaia",
        url="https://gea.esac.esa.int/tap-server/tap",
        description="ESA Gaia Archive TAP (Gaia DR3, Gaia DR4, and pre-matched external catalogs)",
    ),
    "gaia-ari": TapEndpoint(
        name="gaia-ari",
        url="https://gaia.ari.uni-heidelberg.de/tap",
        description="ARI Heidelberg Gaia TAP mirror",
    ),
    "irsa": TapEndpoint(
        name="irsa",
        url="https://irsa.ipac.caltech.edu/TAP",
        description="NASA/IPAC IRSA TAP (AllWISE, CatWISE2020, unWISE, 2MASS, SPHEREx)",
    ),
    "vizier": TapEndpoint(
        name="vizier",
        url="https://tapvizier.cds.unistra.fr/TAPVizieR/tap",
        description="CDS VizieR TAP service",
    ),
    "simbad": TapEndpoint(
        name="simbad",
        url="https://simbad.cds.unistra.fr/simbad/sim-tap",
        description="CDS SIMBAD astronomical object identification TAP service",
    ),
    "simbad-cfa": TapEndpoint(
        name="simbad-cfa",
        url="https://simbad.cfa.harvard.edu/simbad/sim-tap",
        description="CfA Harvard SIMBAD TAP mirror",
    ),
    "ned": TapEndpoint(
        name="ned",
        url="https://ned.ipac.caltech.edu/tap",
        description="NASA/IPAC Extragalactic Database (NED) TAP service",
    ),
    "datalab": TapEndpoint(
        name="datalab",
        url="https://datalab.noirlab.edu/tap",
        description="NOIRLab Astro Data Lab TAP (Legacy Surveys, unWISE, DESI, AllWISE)",
    ),
}


def resolve_endpoint(endpoint: str | TapEndpoint) -> TapEndpoint:
    """Resolve an endpoint key, URL string, or TapEndpoint instance."""
    if isinstance(endpoint, TapEndpoint):
        return endpoint
    if endpoint in TAP_ENDPOINTS:
        return TAP_ENDPOINTS[endpoint]
    if endpoint.startswith(("http://", "https://")):
        return TapEndpoint(name="custom", url=endpoint, description=f"Custom TAP ({endpoint})")
    known = ", ".join(sorted(TAP_ENDPOINTS))
    raise ValueError(f"Unknown TAP endpoint {endpoint!r}. Use a URL or one of: {known}")


def normalize_adql(adql: str) -> str:
    """Normalize whitespace in an ADQL query for deterministic cache keys."""
    return " ".join(adql.strip().split())


def cache_path_for_query(
    cache_dir: Path,
    endpoint_url: str,
    adql: str,
    *,
    maxrec: int | None = None,
    cache_key: str | None = None,
) -> Path:
    """Compute a deterministic Parquet cache path for a TAP query."""
    if cache_key is not None:
        safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", cache_key.strip())
        if not safe_key:
            raise ValueError("cache_key must contain at least one alphanumeric character")
        return cache_dir / f"{safe_key}.parquet"

    payload = f"{endpoint_url}\n{maxrec}\n{normalize_adql(adql)}".encode()
    digest = hashlib.sha256(payload).hexdigest()[:24]
    return cache_dir / f"tap_{digest}.parquet"


def is_transient_tap_error(exc: Exception) -> bool:
    """Return True if an exception looks like a transient TAP/network failure worth retrying."""
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
        return True
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, DALFormatError):
        msg = str(exc)
        if any(
            tok in msg
            for tok in ("ConnectionError", "RemoteDisconnected", "Connection aborted", "Timeout")
        ):
            return True
    if isinstance(exc, DALServiceError):
        code = getattr(exc, "code", None)
        if code in TRANSIENT_HTTP_CODES:
            return True
        msg = str(exc)
        if _HTTP_CODE_RE.search(msg):
            return True
        if any(
            tok in msg
            for tok in ("ConnectionError", "RemoteDisconnected", "Connection aborted", "Timeout")
        ):
            return True
    return False


def _decode_scalar(value: Any) -> Any:
    """Decode bytes/numpy scalars into Python/Polars-friendly values."""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def astropy_table_to_polars(table: Table) -> pl.DataFrame:
    """Convert an Astropy Table (with masked/byte columns) into a Polars DataFrame."""
    if len(table.colnames) == 0:
        return pl.DataFrame()

    columns: dict[str, pl.Series] = {}
    for name in table.colnames:
        col = table[name]
        is_masked = np.ma.isMaskedArray(col)
        mask = np.ma.getmaskarray(col) if is_masked else None
        raw = np.asarray(col.data if is_masked else col)

        if len(raw) == 0:
            columns[name] = pl.Series(name=name, values=[])
            continue

        kind = raw.dtype.kind
        if kind in ("S", "U", "O"):
            values = [
                None if (mask is not None and bool(mask[i])) else _decode_scalar(raw[i])
                for i in range(len(raw))
            ]
            columns[name] = pl.Series(name=name, values=values, strict=False)
        elif mask is not None and bool(np.any(mask)):
            values = [
                None if bool(mask[i]) else raw[i].item()
                for i in range(len(raw))
            ]
            columns[name] = pl.Series(name=name, values=values)
        else:
            # Handle non-native endianness (common in FITS/VOTable binary arrays)
            if raw.dtype.byteorder not in ("=", "|", "<"):
                raw = raw.astype(raw.dtype.newbyteorder("="))
            columns[name] = pl.Series(name=name, values=raw)

    return pl.DataFrame(columns)


class TapClient:
    """IVOA TAP client with exponential-backoff retries and local Parquet caching."""

    def __init__(
        self,
        endpoint: str | TapEndpoint,
        *,
        cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
        max_retries: int = 4,
        backoff_seconds: float = 1.5,
        service: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds must be >= 0")

        self.endpoint = resolve_endpoint(endpoint)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._service = service
        self._sleep = sleep_fn

    @property
    def service(self) -> Any:
        """Lazily instantiated pyvo TAPService."""
        if self._service is None:
            self._service = pyvo.dal.TAPService(self.endpoint.url)
        return self._service

    def query_table(
        self,
        adql: str,
        *,
        mode: Literal["sync", "async"] = "sync",
        maxrec: int | None = None,
        uploads: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Table:
        """Execute an ADQL query and return an Astropy Table."""
        if mode not in ("sync", "async"):
            raise ValueError(f"mode must be 'sync' or 'async', got {mode!r}")

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if mode == "sync":
                    result = self.service.run_sync(
                        adql,
                        language="ADQL",
                        maxrec=maxrec,
                        uploads=uploads,
                    )
                else:
                    result = self.service.run_async(
                        adql,
                        language="ADQL",
                        maxrec=maxrec,
                        uploads=uploads,
                        timeout=timeout,
                    )
                return result.to_table()
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries or not is_transient_tap_error(exc):
                    raise
                delay = self.backoff_seconds * (2 ** (attempt - 1))
                self._sleep(delay)

        assert last_exc is not None
        raise last_exc

    def query(
        self,
        adql: str,
        *,
        mode: Literal["sync", "async"] = "sync",
        maxrec: int | None = None,
        uploads: dict[str, Any] | None = None,
        timeout: float | None = None,
        cache: bool = True,
        cache_key: str | None = None,
        force_refresh: bool = False,
    ) -> pl.DataFrame:
        """Execute an ADQL query and return a Polars DataFrame, with optional Parquet caching."""
        use_cache = (
            cache
            and self.cache_dir is not None
            and (uploads is None or cache_key is not None)
        )

        cache_path: Path | None = None
        if use_cache:
            assert self.cache_dir is not None
            cache_path = cache_path_for_query(
                self.cache_dir,
                self.endpoint.url,
                adql,
                maxrec=maxrec,
                cache_key=cache_key,
            )
            if not force_refresh and cache_path.exists():
                return pl.read_parquet(cache_path)

        table = self.query_table(
            adql,
            mode=mode,
            maxrec=maxrec,
            uploads=uploads,
            timeout=timeout,
        )
        df = astropy_table_to_polars(table)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".parquet.tmp")
            df.write_parquet(tmp_path)
            tmp_path.replace(cache_path)

        return df
