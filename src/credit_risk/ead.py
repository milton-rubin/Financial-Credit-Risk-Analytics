"""Exposure at Default for revolving products."""

import numpy as np
import pandas as pd

from ._checks import require_columns


def realised_ccf(df, limit="limit", drawn="drawn_ref", ead="ead", floor=0.0, cap=1.0):
    """Credit conversion factor: additional drawing over the undrawn amount.

    Lines with nothing left to draw have an undefined CCF and return NaN.
    """
    require_columns(df, [limit, drawn, ead])
    undrawn = df[limit] - df[drawn]
    ccf = (df[ead] - df[drawn]) / undrawn.where(undrawn > 0)
    return ccf.clip(floor, cap)


def ccf_by_utilisation(df, bands=(0, 0.25, 0.5, 0.75, 1.0)):
    """Segment average CCF by utilisation at the reference date."""
    ccf = realised_ccf(df)
    band = pd.cut(df["drawn_ref"] / df["limit"], list(bands), include_lowest=True)
    return ccf.groupby(band, observed=False).agg(["size", "mean", "std"])


def exposure_at_default(limit, drawn, ccf):
    limit, drawn, ccf = (np.asarray(v, dtype=float) for v in (limit, drawn, ccf))
    if (limit < 0).any() or (drawn < 0).any() or (ccf < 0).any():
        raise ValueError("limit, drawn and ccf must be non-negative")
    return drawn + ccf * np.maximum(limit - drawn, 0)
