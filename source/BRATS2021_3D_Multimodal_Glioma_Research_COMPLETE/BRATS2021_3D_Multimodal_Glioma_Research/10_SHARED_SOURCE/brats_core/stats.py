"""Patient-level paired statistics (TN4). The independent unit is the PATIENT; seeds are averaged within patient first.
Never treat seed x patient as independent samples and never use voxels as samples."""
import numpy as np
import pandas as pd
from scipy import stats as sps


def per_patient_mean_over_seeds(df, metric, by=("model", "case_id")):
    """df: rows (model, seed, case_id, metric...) -> one value per (model, patient) = mean over seeds."""
    return df.groupby(list(by))[metric].mean().reset_index()


def paired_delta(df_mean, model_a, model_b, metric, id_col="case_id", model_col="model"):
    """Delta = A - B on the same patients (inner join). Returns aligned (ids, delta)."""
    a = df_mean[df_mean[model_col] == model_a].set_index(id_col)[metric]
    b = df_mean[df_mean[model_col] == model_b].set_index(id_col)[metric]
    ids = a.index.intersection(b.index)
    return ids.to_numpy(), (a.loc[ids] - b.loc[ids]).to_numpy(dtype=float)


def bootstrap_ci(delta, n_boot=10_000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean paired delta, resampling PATIENTS."""
    d = np.asarray(delta, float); d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(1)
    return float(d.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def wilcoxon_signed_rank(delta):
    d = np.asarray(delta, float); d = d[~np.isnan(d)]
    nz = d[d != 0]
    if len(nz) < 1:
        return {"statistic": np.nan, "p_value": 1.0, "n": len(d), "n_nonzero": 0}
    res = sps.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="auto")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "n": int(len(d)), "n_nonzero": int(len(nz))}


def effect_sizes(delta):
    d = np.asarray(delta, float); d = d[~np.isnan(d)]
    dz = float(d.mean() / d.std(ddof=1)) if len(d) > 1 and d.std(ddof=1) > 0 else np.nan     # Cohen's d_z
    nz = d[d != 0]
    if len(nz):
        ranks = sps.rankdata(np.abs(nz)); rb = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())  # matched-pairs rank-biserial
    else:
        rb = 0.0
    return {"cohen_dz": dz, "rank_biserial": rb}


def holm(p_values, alpha=0.05):
    """Holm-Bonferroni step-down. Returns (adjusted p-values, reject flags) in the input order."""
    p = np.asarray(p_values, float); m = len(p)
    order = np.argsort(p); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(running, 1.0)
    return adj, adj < alpha


def compare_models(df, ours, baselines, metrics, n_boot=10_000, seed=0):
    """Full TN4 table: for each baseline x metric -> mean delta, 95% CI, Wilcoxon p, Holm-adjusted p, effect sizes."""
    dm = {m: per_patient_mean_over_seeds(df, m) for m in metrics}
    rows = []
    for b in baselines:
        for m in metrics:
            ids, d = paired_delta(dm[m], ours, b, m)
            mean, lo, hi = bootstrap_ci(d, n_boot, seed=seed)
            w = wilcoxon_signed_rank(d)
            rows.append({"ours": ours, "baseline": b, "metric": m, "n_patients": len(ids), "mean_delta": mean, "ci95_lo": lo, "ci95_hi": hi,
                         "p_wilcoxon": w["p_value"], **effect_sizes(d)})
    out = pd.DataFrame(rows)
    out["p_holm"], out["reject_holm_0.05"] = holm(out["p_wilcoxon"].to_numpy())
    return out
