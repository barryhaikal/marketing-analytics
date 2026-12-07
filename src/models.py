"""Model helpers: brand fixed-effects OLS / fractional logit, wild cluster
bootstrap (few clusters), within-brand permutation tests, tidy tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Webb (2014) 6-point weights: recommended when the number of clusters is small (<~12).
_WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def fe_ols(formula: str, data: pd.DataFrame, cov: str = "HC3"):
    """OLS (formula should include C(Brand_ID) for brand fixed effects)."""
    return smf.ols(formula, data=data).fit(cov_type=cov)


def frac_logit(formula: str, data: pd.DataFrame):
    """Papke-Wooldridge fractional logit: binomial quasi-likelihood on a 0-1
    proportion, one ad = one observation, robust (sandwich) SEs."""
    return smf.glm(formula, data=data, family=sm.families.Binomial()).fit(cov_type="HC1")


def wild_cluster_bootstrap(
    formula: str,
    data: pd.DataFrame,
    param: str,
    cluster: str = "Brand_ID",
    B: int = 9999,
    seed: int = 42,
) -> dict:
    """WCR (restricted, null imposed) wild cluster bootstrap p-value for H0: param = 0
    in an OLS model, with Webb weights and CR1 cluster-robust t statistics.
    Vectorised over bootstrap draws."""
    y, X = patsy.dmatrices(formula, data, return_type="dataframe", NA_action="drop")
    cl = data.loc[y.index, cluster].astype(str).to_numpy()
    if param not in X.columns:
        raise KeyError(f"{param!r} not in design columns: {list(X.columns)}")
    yv, Xv = y.to_numpy().ravel(), X.to_numpy()
    n, k = Xv.shape
    j = list(X.columns).index(param)
    groups, g_idx = np.unique(cl, return_inverse=True)
    G = len(groups)

    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    a = XtX_inv[j]  # row j of (X'X)^-1
    corr = (G / (G - 1)) * ((n - 1) / (n - k))

    def t_stats(Y):  # Y: n x m
        beta = XtX_inv @ Xv.T @ Y
        resid = Y - Xv @ beta
        # a . X_g' u_g for each cluster -> G x m
        s = np.zeros((G, Y.shape[1]))
        aX = Xv @ a  # n
        np.add.at(s, g_idx, aX[:, None] * resid)
        se = np.sqrt(corr * (s ** 2).sum(axis=0))
        return beta[j] / se, beta[j], se

    t0, b0, se0 = t_stats(yv[:, None])

    # Restricted model (param = 0)
    Xr = np.delete(Xv, j, axis=1)
    br = np.linalg.lstsq(Xr, yv, rcond=None)[0]
    fit_r = Xr @ br
    u_r = yv - fit_r

    rng = np.random.default_rng(seed)
    t_boot = []
    chunk = 2000
    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        w = rng.choice(_WEBB, size=(G, m))
        Ystar = fit_r[:, None] + u_r[:, None] * w[g_idx]
        t_boot.append(t_stats(Ystar)[0])
    t_boot = np.concatenate(t_boot)
    p = (np.abs(t_boot) >= np.abs(t0[0])).mean()
    return {"param": param, "coef": float(b0[0]), "se_cr1": float(se0[0]),
            "t": float(t0[0]), "p_wcb": float(p), "clusters": G, "n": n, "B": B}


def within_brand_permutation(
    data: pd.DataFrame, y: str, group_col: str, a, b,
    brand: str = "Brand_ID", n_perm: int = 9999, seed: int = 0,
) -> dict:
    """Difference in brand-demeaned mean of `y` between groups a and b, with a
    permutation test that shuffles group labels *within* each brand."""
    d = data[[y, group_col, brand]].dropna().copy()
    d = d[d[group_col].isin([a, b])]
    d["y_dm"] = d[y] - d.groupby(brand, observed=True)[y].transform("mean")
    lab = (d[group_col] == a).to_numpy()
    yv = d["y_dm"].to_numpy()
    obs = yv[lab].mean() - yv[~lab].mean()
    rng = np.random.default_rng(seed)
    brands = d[brand].astype(str).to_numpy()
    idx_by_brand = [np.where(brands == g)[0] for g in np.unique(brands)]
    count = 0
    for _ in range(n_perm):
        perm = lab.copy()
        for idx in idx_by_brand:
            perm[idx] = rng.permutation(perm[idx])
        diff = yv[perm].mean() - yv[~perm].mean()
        count += abs(diff) >= abs(obs)
    return {"y": y, "a": a, "b": b, "n_a": int(lab.sum()), "n_b": int((~lab).sum()),
            "diff_within_brand": float(obs), "p_perm": (count + 1) / (n_perm + 1)}


def tidy(res, terms: list[str] | None = None, label: str | None = None) -> pd.DataFrame:
    """Coefficient table, optionally filtered to terms containing any of `terms`."""
    ci = res.conf_int()
    out = pd.DataFrame({
        "coef": res.params, "se": res.bse, "p": res.pvalues,
        "ci_low": ci.iloc[:, 0], "ci_high": ci.iloc[:, 1],
    })
    if terms is not None:
        out = out[[any(t in i for t in terms) for i in out.index]]
    if label is not None:
        out.insert(0, "model", label)
    return out
