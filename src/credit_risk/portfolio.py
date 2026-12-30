"""Portfolio monitoring: delinquency, roll rates, migration, vintages, concentration.

Panel inputs have one row per loan and month with ``loan_id, month, dpd, balance``
and, where stated, ``cohort, mob, amount, status``.
"""

import itertools

import numpy as np
import pandas as pd

from ._checks import require_columns

BUCKETS = ["current", "1-29", "30-59", "60-89", "90+"]
STATES = [*BUCKETS, "closed", "written_off"]


def bucket(dpd):
    values = np.asarray(dpd)
    if (values < 0).any():
        raise ValueError("dpd cannot be negative")
    codes = np.searchsorted([0, 29, 59, 89], values, side="left")
    return pd.Categorical.from_codes(codes, categories=BUCKETS, ordered=True)


def states(panel):
    """Delinquency bucket, overridden by exit status when available."""
    out = pd.Series(np.asarray(bucket(panel["dpd"]), dtype=object), index=panel.index)
    if "status" in panel:
        exited = panel["status"].isin(["closed", "written_off"])
        out = out.where(~exited, panel["status"].astype(object))
    return out


def delinquency_kpis(panel, allowance=None):
    """Monthly Over 30/60/90 and NPL ratios on open balances.

    ``allowance`` is an optional Series of loss provisions indexed by month, used
    for the coverage ratio. Written-off loans are excluded from the stock, so
    read the ratios together with write-offs.
    """
    require_columns(panel, ["month", "dpd", "balance"])
    open_ = panel[panel["status"] == "open"] if "status" in panel else panel
    total = open_.groupby("month")["balance"].sum()
    out = pd.DataFrame({"balance": total})
    for days in (30, 60, 90):
        late = open_["balance"].where(open_["dpd"] >= days, 0.0)
        out[f"over{days}"] = late.groupby(open_["month"]).sum() / total
    out["npl_ratio"] = out["over90"]
    if allowance is not None:
        npl = out["npl_ratio"] * total
        out["coverage"] = allowance.reindex(out.index) / npl.where(npl > 0)
    return out


def transitions(panel, horizon=1, weight=None):
    """Migration matrix from each open state to the state ``horizon`` months later.

    Loans that exit before the horizon are counted in their exit state. Pass
    ``weight="balance"`` to weight by the balance at the start of the period.
    """
    require_columns(panel, ["loan_id", "month", "dpd", "balance"])
    if horizon < 1:
        raise ValueError("horizon must be at least one month")
    df = panel[["loan_id", "month", "balance"]].copy()
    df["from"] = states(panel)
    df = df[df["from"].isin(BUCKETS)]
    df["target"] = df["month"] + horizon
    future = pd.DataFrame({"loan_id": panel["loan_id"], "target": panel["month"],
                           "to": states(panel)})
    merged = df.merge(future, on=["loan_id", "target"], how="left")
    exits = panel.assign(state=states(panel))
    exits = exits[exits["state"].isin(["closed", "written_off"])]
    exits = exits.set_index("loan_id")[["month", "state"]]
    gone = merged["to"].isna()
    exit_month = merged["loan_id"].map(exits["month"])
    use_exit = gone & (exit_month <= merged["target"])
    merged.loc[use_exit, "to"] = merged.loc[use_exit, "loan_id"].map(exits["state"])
    merged = merged.dropna(subset=["to"])        # beyond the observation window
    values = merged[weight] if weight else 1.0
    table = merged.assign(w=values).pivot_table(
        index="from", columns="to", values="w", aggfunc="sum", fill_value=0.0)
    table = table.reindex(index=BUCKETS, columns=STATES, fill_value=0.0).astype(float)
    return table.div(table.sum(axis=1).replace(0, np.nan), axis=0)


def roll_rates(panel, weight=None):
    """Monthly share of each bucket that rolls into the next, more severe, bucket."""
    frames = {}
    for month in sorted(panel["month"].unique())[:-1]:
        matrix = transitions(panel[panel["month"].isin([month, month + 1])], 1, weight)
        frames[month + 1] = {f"{a} -> {b}": matrix.loc[a, b]
                             for a, b in itertools.pairwise(BUCKETS)}
    return pd.DataFrame(frames).T.rename_axis("month")


def vintage_curves(panel, threshold=90):
    """Cumulative share of each cohort ever reaching ``threshold`` DPD, by months on book."""
    require_columns(panel, ["loan_id", "cohort", "mob", "dpd", "month"])
    size = panel.groupby("cohort")["loan_id"].nunique()
    first_bad = panel[panel["dpd"] >= threshold].groupby(["cohort", "loan_id"])["mob"].min()
    last_month = panel["month"].max()
    max_mob = int(panel["mob"].max())
    out = pd.DataFrame(np.nan, index=size.index, columns=range(max_mob + 1))
    for cohort in size.index:
        observed = min(max_mob, int(last_month - cohort))
        has_bad = cohort in first_bad.index.get_level_values(0)
        mobs = first_bad.loc[cohort].to_numpy() if has_bad else []
        counts = np.bincount(np.asarray(mobs, dtype=int), minlength=max_mob + 1)
        out.loc[cohort, range(observed + 1)] = counts.cumsum()[:observed + 1] / size[cohort]
    return out


def cohort_pool_factor(panel):
    """Outstanding balance as a share of the originated amount, by cohort and MOB."""
    require_columns(panel, ["loan_id", "cohort", "mob", "balance", "amount"])
    originated = panel.drop_duplicates("loan_id").groupby("cohort")["amount"].sum()
    balance = panel.pivot_table(index="cohort", columns="mob", values="balance", aggfunc="sum")
    return balance.div(originated, axis=0)


def concentration(exposures, segment=None, top=10):
    """Herfindahl-Hirschman index, effective number and top-N share."""
    x = pd.Series(exposures, dtype=float)
    if (x < 0).any() or x.sum() <= 0:
        raise ValueError("exposures must be non-negative with a positive total")
    if segment is not None:
        x = x.groupby(np.asarray(segment)).sum()
    share = x / x.sum()
    hhi = float((share**2).sum())
    return {"hhi": hhi, "effective_number": 1 / hhi,
            "top_share": float(share.nlargest(top).sum())}
