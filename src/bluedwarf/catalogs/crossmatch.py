"""Sky coordinate cross-matching utilities for combining downloaded catalogs locally."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import polars as pl
from astropy.coordinates import SkyCoord


def crossmatch_sky(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    max_sep_arcsec: float = 2.0,
    left_ra: str = "ra",
    left_dec: str = "dec",
    right_ra: str = "ra",
    right_dec: str = "dec",
    right_prefix: str = "wise_",
    sep_column: str = "match_sep_arcsec",
) -> pl.DataFrame:
    """Nearest-neighbour ICRS sky cross-match between two Polars catalog DataFrames.

    Useful for pairing Gaia DR4 sources with IRSA AllWISE or CatWISE2020 downloads
    where a server-side best-neighbour join table is not yet available.
    """
    if max_sep_arcsec <= 0:
        raise ValueError(f"max_sep_arcsec must be positive, got {max_sep_arcsec!r}")

    right_renamed = right.rename(
        {col: f"{right_prefix}{col}" if col in left.columns else col for col in right.columns}
    )

    if left.is_empty() or right.is_empty():
        empty_right = right_renamed.clear()
        empty_sep = pl.DataFrame({sep_column: pl.Series([], dtype=pl.Float64)})
        return pl.concat([left.clear(), empty_sep, empty_right], how="horizontal")

    left_valid = left.filter(pl.col(left_ra).is_not_null() & pl.col(left_dec).is_not_null())
    right_valid_mask = right[right_ra].is_not_null() & right[right_dec].is_not_null()
    right_valid = right.filter(right_valid_mask)
    right_renamed_valid = right_renamed.filter(right_valid_mask)

    if left_valid.is_empty() or right_valid.is_empty():
        empty_right = right_renamed.clear()
        empty_sep = pl.DataFrame({sep_column: pl.Series([], dtype=pl.Float64)})
        return pl.concat([left.clear(), empty_sep, empty_right], how="horizontal")

    left_coords = SkyCoord(
        ra=left_valid[left_ra].to_numpy() * u.deg,
        dec=left_valid[left_dec].to_numpy() * u.deg,
        frame="icrs",
    )
    right_coords = SkyCoord(
        ra=right_valid[right_ra].to_numpy() * u.deg,
        dec=right_valid[right_dec].to_numpy() * u.deg,
        frame="icrs",
    )

    idx, sep2d, _ = left_coords.match_to_catalog_sky(right_coords)
    sep_arcsec = sep2d.to_value(u.arcsec)
    keep = sep_arcsec <= max_sep_arcsec

    matched_left = left_valid.filter(pl.Series(keep))
    matched_right = right_renamed_valid[np.asarray(idx[keep], dtype=np.int64)]
    sep_df = pl.DataFrame({sep_column: sep_arcsec[keep]})

    return pl.concat([matched_left, sep_df, matched_right], how="horizontal")
