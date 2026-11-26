"""
modules/hypothesis_tests.py  -  PRACTICAL 7: Hypothesis Testing
Z-test, T-test (one-sample, two-sample, paired), F-test (variance ratio + ANOVA), Chi-square test
(independence + goodness of fit), all on the Superstore data.

Run on its own:   python modules/hypothesis_tests.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ALPHA_DEFAULT = 0.05
NUMERIC_COLUMNS = ["Sales", "Profit", "Quantity", "Discount"]
GROUP_COLUMNS = ["Region", "Category", "Segment", "Ship Mode"]

THEORY = {
    "Hypothesis testing": "H0 (null) = 'no effect / no difference'. H1 (alternative) = 'there is an effect'. We compute a "
                          "test statistic and a p-value. If p-value < alpha (usually 0.05) we REJECT H0, otherwise we "
                          "FAIL TO REJECT H0.",
    "Z-test": "Compares a mean with a value (or two means) when the population standard deviation is KNOWN or the "
              "sample is large (n >= 30). z = (x_bar - mu0) / (sigma / sqrt(n)). Uses the normal distribution.",
    "T-test": "Same idea as the z-test but sigma is UNKNOWN and estimated from the sample. t = (x_bar - mu0) / (s / sqrt(n)). "
              "Uses the t-distribution (df = n-1). Types: one-sample, two-sample (independent), paired.",
    "F-test": "Compares VARIANCES. F = s1^2 / s2^2 (two groups). ANOVA F-test compares the MEANS of 3 or more groups "
              "by comparing between-group variance with within-group variance.",
    "Chi-square test": "For CATEGORICAL data. Independence test: are two categorical variables related? "
                       "chi2 = sum((Observed - Expected)^2 / Expected). Goodness of fit: does the data follow an expected "
                       "distribution?",
}


# ------------------------------------------------------------------ helpers
def _decision(p, alpha):
    return ("REJECT H0 (significant)" if p < alpha else "FAIL TO REJECT H0 (not significant)")


def _tail_p(stat_cdf_two, stat, alternative, dist_cdf):
    """Return p-value for 'two-sided', 'greater' or 'less'."""
    if alternative == "two-sided":
        return float(2 * min(dist_cdf(stat), 1 - dist_cdf(stat)))
    if alternative == "greater":
        return float(1 - dist_cdf(stat))
    if alternative == "less":
        return float(dist_cdf(stat))
    raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")


def _clean(x):
    return pd.Series(x).dropna().astype(float)


def _result(name, h0, h1, stat_name, stat, p, alpha, extra=None, critical=None):
    out = {"test": name, "H0": h0, "H1": h1, "statistic_name": stat_name, "statistic": float(stat),
           "p_value": float(p), "alpha": alpha, "reject_H0": bool(p < alpha), "decision": _decision(p, alpha),
           "critical_value": critical, "details": extra or {}}
    return out


# ------------------------------------------------------------------ Z-TEST
def z_test_one_sample(x, mu0, sigma=None, alpha=ALPHA_DEFAULT, alternative="two-sided"):
    """One-sample z-test. sigma = known population std (default: std of x, fine for large n)."""
    x = _clean(x)
    n, mean = len(x), x.mean()
    sigma = float(sigma) if sigma else float(x.std(ddof=1))
    z = (mean - mu0) / (sigma / np.sqrt(n))
    p = _tail_p(None, z, alternative, stats.norm.cdf)
    crit = float(stats.norm.ppf(1 - alpha / (2 if alternative == "two-sided" else 1)))
    return _result("One-sample Z-test", f"mean = {mu0:g}",
                   {"two-sided": f"mean != {mu0:g}", "greater": f"mean > {mu0:g}", "less": f"mean < {mu0:g}"}[alternative],
                   "z", z, p, alpha, {"n": n, "sample_mean": float(mean), "sigma_used": sigma}, crit)


def z_test_two_sample(x1, x2, alpha=ALPHA_DEFAULT, alternative="two-sided"):
    """Two-sample z-test for the difference of means (large samples, sample std used as sigma)."""
    a, b = _clean(x1), _clean(x2)
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = (a.mean() - b.mean()) / se
    p = _tail_p(None, z, alternative, stats.norm.cdf)
    crit = float(stats.norm.ppf(1 - alpha / (2 if alternative == "two-sided" else 1)))
    return _result("Two-sample Z-test", "mean1 = mean2",
                   {"two-sided": "mean1 != mean2", "greater": "mean1 > mean2", "less": "mean1 < mean2"}[alternative],
                   "z", z, p, alpha, {"n1": len(a), "n2": len(b), "mean1": float(a.mean()), "mean2": float(b.mean())}, crit)


# ------------------------------------------------------------------ T-TEST
def t_test_one_sample(x, mu0, alpha=ALPHA_DEFAULT, alternative="two-sided"):
    x = _clean(x)
    t, p = stats.ttest_1samp(x, mu0, alternative=alternative)
    df_ = len(x) - 1
    crit = float(stats.t.ppf(1 - alpha / (2 if alternative == "two-sided" else 1), df_))
    return _result("One-sample T-test", f"mean = {mu0:g}",
                   {"two-sided": f"mean != {mu0:g}", "greater": f"mean > {mu0:g}", "less": f"mean < {mu0:g}"}[alternative],
                   "t", t, p, alpha, {"n": len(x), "df": df_, "sample_mean": float(x.mean())}, crit)


def t_test_two_sample(x1, x2, equal_var=False, alpha=ALPHA_DEFAULT, alternative="two-sided"):
    """Independent two-sample t-test (Welch by default; equal_var=True gives Student's t-test)."""
    a, b = _clean(x1), _clean(x2)
    t, p = stats.ttest_ind(a, b, equal_var=equal_var, alternative=alternative)
    if equal_var:
        df_ = len(a) + len(b) - 2
    else:
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        df_ = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    crit = float(stats.t.ppf(1 - alpha / (2 if alternative == "two-sided" else 1), df_))
    return _result("Two-sample T-test" + (" (equal variance)" if equal_var else " (Welch)"), "mean1 = mean2",
                   {"two-sided": "mean1 != mean2", "greater": "mean1 > mean2", "less": "mean1 < mean2"}[alternative],
                   "t", t, p, alpha, {"n1": len(a), "n2": len(b), "df": float(df_),
                                      "mean1": float(a.mean()), "mean2": float(b.mean())}, crit)


def t_test_paired(x1, x2, alpha=ALPHA_DEFAULT, alternative="two-sided"):
    """Paired t-test: the same units measured twice (e.g. Sales before vs after)."""
    a, b = np.asarray(x1, float), np.asarray(x2, float)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    t, p = stats.ttest_rel(a, b, alternative=alternative)
    df_ = len(a) - 1
    crit = float(stats.t.ppf(1 - alpha / (2 if alternative == "two-sided" else 1), df_))
    return _result("Paired T-test", "mean difference = 0",
                   {"two-sided": "mean difference != 0", "greater": "mean difference > 0", "less": "mean difference < 0"}[alternative],
                   "t", t, p, alpha, {"pairs": len(a), "df": df_, "mean_difference": float((a - b).mean())}, crit)


# ------------------------------------------------------------------ F-TEST
def f_test_variance(x1, x2, alpha=ALPHA_DEFAULT):
    """Two-sample F-test for equality of variances (F = larger variance / smaller variance is NOT forced:
    F = var1 / var2, two-sided p-value)."""
    a, b = _clean(x1), _clean(x2)
    f = a.var(ddof=1) / b.var(ddof=1)
    d1, d2 = len(a) - 1, len(b) - 1
    p = float(2 * min(stats.f.cdf(f, d1, d2), 1 - stats.f.cdf(f, d1, d2)))
    crit_hi = float(stats.f.ppf(1 - alpha / 2, d1, d2))
    return _result("F-test for two variances", "variance1 = variance2", "variance1 != variance2", "F", f, p, alpha,
                   {"var1": float(a.var(ddof=1)), "var2": float(b.var(ddof=1)), "df1": d1, "df2": d2,
                    "critical_low": float(stats.f.ppf(alpha / 2, d1, d2))}, crit_hi)


def f_test_anova(groups: dict, alpha=ALPHA_DEFAULT):
    """One-way ANOVA F-test: are the means of 3+ groups equal? groups = {name: values}."""
    clean = {k: _clean(v) for k, v in groups.items()}
    clean = {k: v for k, v in clean.items() if len(v) > 1}
    f, p = stats.f_oneway(*clean.values())
    k, n = len(clean), sum(len(v) for v in clean.values())
    crit = float(stats.f.ppf(1 - alpha, k - 1, n - k))
    table = pd.DataFrame({"Group": list(clean), "n": [len(v) for v in clean.values()],
                          "Mean": [v.mean() for v in clean.values()], "Std": [v.std(ddof=1) for v in clean.values()]}).round(3)
    return _result("One-way ANOVA (F-test)", "all group means are equal", "at least one group mean is different",
                   "F", f, p, alpha, {"df_between": k - 1, "df_within": n - k, "table": table}, crit)


# ------------------------------------------------------------------ CHI-SQUARE
def chi_square_independence(df: pd.DataFrame, col1: str, col2: str, alpha=ALPHA_DEFAULT):
    """Chi-square test of independence between two categorical columns."""
    observed = pd.crosstab(df[col1], df[col2])
    chi2, p, dof, expected = stats.chi2_contingency(observed)
    expected = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
    n = observed.values.sum()
    cramers_v = float(np.sqrt(chi2 / (n * (min(observed.shape) - 1)))) if min(observed.shape) > 1 else 0.0
    crit = float(stats.chi2.ppf(1 - alpha, dof))
    return _result("Chi-square test of independence", f"'{col1}' and '{col2}' are independent",
                   f"'{col1}' and '{col2}' are related", "chi2", chi2, p, alpha,
                   {"dof": int(dof), "cramers_v": cramers_v, "observed": observed, "expected": expected.round(2),
                    "min_expected": float(expected.values.min())}, crit)


def chi_square_goodness_of_fit(df: pd.DataFrame, col: str, expected_props=None, alpha=ALPHA_DEFAULT):
    """Goodness of fit: do the category counts match the expected proportions (default: all equal)?"""
    observed = df[col].value_counts().sort_index()
    k = len(observed)
    props = np.full(k, 1.0 / k) if expected_props is None else np.asarray(expected_props, float) / np.sum(expected_props)
    expected = props * observed.sum()
    chi2, p = stats.chisquare(observed.values, expected)
    table = pd.DataFrame({col: observed.index, "Observed": observed.values, "Expected": expected.round(2)})
    crit = float(stats.chi2.ppf(1 - alpha, k - 1))
    return _result("Chi-square goodness-of-fit test", f"'{col}' follows the expected distribution",
                   f"'{col}' does not follow the expected distribution", "chi2", chi2, p, alpha,
                   {"dof": k - 1, "table": table}, crit)


# ------------------------------------------------------------------ plots
def plot_test_distribution(res, kind):
    """Draw the sampling distribution, the rejection region(s) and the test statistic. kind: z, t, F, chi2."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    s, a = res["statistic"], res["alpha"]
    d = res["details"]
    if kind == "z":
        x = np.linspace(-4.5, 4.5, 400); y = stats.norm.pdf(x)
    elif kind == "t":
        dfv = d.get("df", 30); x = np.linspace(-4.5, 4.5, 400); y = stats.t.pdf(x, dfv)
    elif kind == "F":
        d1, d2 = d.get("df1", d.get("df_between")), d.get("df2", d.get("df_within"))
        x = np.linspace(0.001, max(5, s * 1.3), 400); y = stats.f.pdf(x, d1, d2)
    else:
        dfv = d["dof"]; x = np.linspace(0.001, max(dfv * 3, s * 1.3), 400); y = stats.chi2.pdf(x, dfv)
    ax.plot(x, y, color="#1f7a8c")
    crit = res["critical_value"]
    if crit is not None:
        if kind in ("z", "t"):
            ax.fill_between(x, y, where=np.abs(x) >= abs(crit), color="#e4572e", alpha=0.35, label="rejection region")
        else:
            ax.fill_between(x, y, where=x >= crit, color="#e4572e", alpha=0.35, label="rejection region")
    ax.axvline(s, color="black", linestyle="--", label=f"{res['statistic_name']} = {s:.3f}")
    ax.set_title(f"{res['test']}  (p = {res['p_value']:.4g})")
    ax.legend()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ convenience demo
def run_all_demo(df: pd.DataFrame, alpha=ALPHA_DEFAULT) -> dict:
    """Run one example of every test on the Superstore data (used by main() and run_all.py)."""
    out = {}
    mu0 = float(df["Sales"].median())
    out["z_one"] = z_test_one_sample(df["Sales"], mu0=df["Sales"].mean() * 0.95, sigma=df["Sales"].std(ddof=1), alpha=alpha)
    regions = sorted(df["Region"].unique())
    a, b = df[df["Region"] == regions[0]]["Profit"], df[df["Region"] == regions[1]]["Profit"]
    out["z_two"] = z_test_two_sample(a, b, alpha)
    out["t_one"] = t_test_one_sample(df["Quantity"], mu0=3.5, alpha=alpha)
    out["t_two"] = t_test_two_sample(a, b, alpha=alpha)
    # paired: mean sales of every Sub-Category in the first year vs the last year (same units measured twice)
    yrs = sorted(df["Order Year"].unique())
    pv = df[df["Order Year"].isin([yrs[0], yrs[-1]])].pivot_table(index="Sub-Category", columns="Order Year",
                                                                   values="Sales", aggfunc="mean").dropna()
    out["t_paired"] = t_test_paired(pv[yrs[0]], pv[yrs[-1]], alpha)
    out["f_var"] = f_test_variance(a, b, alpha)
    out["f_anova"] = f_test_anova({g: part["Sales"] for g, part in df.groupby("Region")}, alpha)
    out["chi_ind"] = chi_square_independence(df, "Category", "Region", alpha)
    out["chi_fit"] = chi_square_goodness_of_fit(df, "Segment", alpha=alpha)
    return out


def main():
    from modules.data_loader import load_clean_data

    df, _, source, is_sample = load_clean_data()
    print("Data source:", source, "(SYNTHETIC - numbers below are NOT real results)" if is_sample else "")
    for key, r in run_all_demo(df).items():
        print(f"\n--- {r['test']} ---")
        print(f"H0: {r['H0']}\nH1: {r['H1']}")
        print(f"{r['statistic_name']} = {r['statistic']:.4f}   p-value = {r['p_value']:.4g}   alpha = {r['alpha']}")
        print("Decision:", r["decision"])


if __name__ == "__main__":
    main()
