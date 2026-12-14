"""
analysis.py - Cancer County Level Data Analysis and Visualization.

Implements the ten objectives of the AAT project using the cleaned
dataset from clean.py. Each objective prints its key results and saves
its chart to the outputs/ folder.

Objectives:
    1. Dataset overview (structure, quality, risk-level composition)
    2. Distribution of cancer mortality rates
    3. Average mortality compared across states
    4. Counties with the highest and lowest mortality
    5. Healthcare access vs mortality (correlation and regression)
    6. Mortality across poverty quartiles (Kruskal-Wallis test)
    7. Multivariate relationships (correlation heatmap, regression)
    8. County clustering by risk-factor profile (K-Means and PCA)
    9. Anomaly detection (Isolation Forest)
   10. Composite Cancer Burden Index and weight sensitivity

Run:
    python clean.py      (optional, checks the data)
    python analysis.py
"""

import os

import matplotlib
matplotlib.use("Agg")  # save charts to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from clean import load_clean

# Chart colours used throughout the report figures.
TEAL, VIO, ROSE = "#1b9aaa", "#6c5ce7", "#e84393"
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid")

MOR = "Cancer_Mortality_Rate"

# Ten risk-factor columns used in the multivariate analysis (Objective 7).
# Income_n is the numeric version of Median_Household_Income.
FAC = ["Poverty_Rate", "Unemployment_Rate", "Income_n", "Obesity_Rate",
       "Smoking_Rate", "Physical_Inactivity_Rate", "Healthcare_Access_Rate",
       "Primary_Care_Physicians_Per_100k", "Air_Pollution_PM25", "Median_Age"]

# Eight risk-factor columns used for clustering (Objective 8).
F8 = ["Poverty_Rate", "Unemployment_Rate", "Obesity_Rate", "Smoking_Rate",
      "Physical_Inactivity_Rate", "Healthcare_Access_Rate",
      "Primary_Care_Physicians_Per_100k", "Air_Pollution_PM25"]

# The four cancer outcome measures (Objectives 9 and 10).
F9 = ["Cancer_Incidence_Rate", MOR, "Cancer_Prevalence_Rate",
      "Five_Year_Survival_Rate"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print(f"  [chart saved: {OUT}/{name}]")


def objective1(df, rep):
    """Dataset overview: shape, quality and risk-level composition."""
    print("\nObjective 1: Understanding the dataset")
    print(f"  Shape: {df.shape[0]} counties x {rep['cols']} attributes")
    print(f"  Missing cells: {rep['missing']}, "
          f"duplicate rows: {rep['dup_rows']}")
    print(f"  States/DC covered: {df.State.nunique()} "
          f"(Texas has the most counties: {(df.State == 'Texas').sum()})")
    print(f"  Mean incidence {df.Cancer_Incidence_Rate.mean():.1f}, "
          f"mean mortality {df[MOR].mean():.1f}, "
          f"mean five-year survival {df.Five_Year_Survival_Rate.mean():.1f}%")

    vc = df["Cancer_Risk_Level"].value_counts().reindex(
        ["Low", "Medium", "High"])
    for level, count in vc.items():
        print(f"  Risk level {level}: {count} counties "
              f"({count / len(df) * 100:.1f}%)")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(vc.index, vc.values, color=[TEAL, VIO, ROSE])
    ax.set_xlabel("Cancer Risk Level")
    ax.set_ylabel("Number of counties")
    ax.set_title("Figure 8.1: What does the dataset contain?")
    save(fig, "fig8_1_risk_levels.png")


def objective2(df):
    """Distribution of cancer mortality rates."""
    print("\nObjective 2: Distribution of cancer mortality rates")
    m = df[MOR]
    print(f"  Mean {m.mean():.1f}, median {m.median():.1f}, "
          f"SD {m.std():.1f}, skewness {stats.skew(m):.2f}")
    print(f"  Range {m.min():.1f} to {m.max():.1f}; "
          f"{(m == m.max()).sum()} counties share the maximum")
    print(f"  Middle 50% between {m.quantile(0.25):.1f} and "
          f"{m.quantile(0.75):.1f} (IQR = "
          f"{m.quantile(0.75) - m.quantile(0.25):.1f})")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(m, bins=22, kde=True, color=VIO, ax=ax)
    ax.axvline(m.mean(), color=ROSE, label=f"Mean {m.mean():.1f}")
    ax.axvline(m.median(), color=TEAL, ls="--",
               label=f"Median {m.median():.1f}")
    ax.set_xlabel("Cancer Mortality Rate")
    ax.set_ylabel("Number of counties")
    ax.set_title("Figure 8.2: How are mortality rates spread across counties?")
    ax.legend()
    save(fig, "fig8_2_mortality_distribution.png")


def objective3(df):
    """Average mortality compared across states (>= 15 counties)."""
    print("\nObjective 3: Mortality rate across states")
    g = df.groupby("ST")[MOR].agg(["mean", "count"])
    g = g[g["count"] >= 15].sort_values("mean", ascending=False)
    print(f"  States with at least 15 counties: {len(g)}")
    print(f"  Highest mean: {g.index[0]} ({g['mean'].iloc[0]:.1f}); "
          f"lowest mean: {g.index[-1]} ({g['mean'].iloc[-1]:.1f})")
    print(f"  Top three: {', '.join(g.index[:3])}; "
          f"bottom three: {', '.join(g.index[-3:])}")
    print(f"  {(g['mean'] > df[MOR].mean()).sum()} of {len(g)} states are "
          f"above the overall mean {df[MOR].mean():.1f}")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(g.index, g["mean"], color=VIO)
    ax.axhline(df[MOR].mean(), color=ROSE, ls="--",
               label=f"Overall mean {df[MOR].mean():.1f}")
    ax.set_xlabel("State")
    ax.set_ylabel("Mean Cancer Mortality Rate")
    ax.set_title("Figure 8.4: Which states have higher mortality on average?")
    ax.legend()
    save(fig, "fig8_4_state_mortality.png")


def objective4(df):
    """Counties with the highest and lowest mortality."""
    print("\nObjective 4: Counties with highest and lowest mortality")
    s = df.sort_values(MOR)
    lowest, highest = s.head(10), s.tail(10)
    print("  Lowest:", ", ".join(
        f"{r.Label} ({getattr(r, MOR):.1f})" for r in lowest.head(3).itertuples()))
    print(f"  {(df[MOR] == df[MOR].max()).sum()} counties tie for highest "
          f"at {df[MOR].max():.1f} (e.g. "
          + ", ".join(highest.Label.head(3)) + ")")
    print(f"  Top rate is {df[MOR].max() / df[MOR].min():.2f}x the lowest")
    print(f"  Mean five-year survival: top 10 "
          f"{highest.Five_Year_Survival_Rate.mean():.1f}%, bottom 10 "
          f"{lowest.Five_Year_Survival_Rate.mean():.1f}%")

    sel = pd.concat([lowest, highest]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    colours = [ROSE if v == df[MOR].max() else TEAL if v <= lowest[MOR].max()
               else VIO for v in sel[MOR]]
    ax.barh(sel.Label, sel[MOR], color=colours)
    ax.set_xlabel("Cancer Mortality Rate")
    ax.set_title("Figure 8.3: Which counties have the highest and "
                 "lowest mortality?")
    save(fig, "fig8_3_extreme_counties.png")


def objective5(df):
    """Healthcare access vs mortality: correlation and regression."""
    print("\nObjective 5: Healthcare access vs mortality")
    lr = stats.linregress(df["Healthcare_Access_Rate"], df[MOR])
    r2 = lr.rvalue ** 2
    print(f"  Pearson r = {lr.rvalue:.2f} (p = {lr.pvalue:.2e})")
    print(f"  Slope = {lr.slope:.2f}: +10 points of access goes with "
          f"about {abs(lr.slope) * 10:.1f} fewer mortality units")
    print(f"  R-squared = {r2:.2f}")
    for access in (60, 90):
        print(f"  Predicted mortality at {access}% access: "
              f"{lr.intercept + lr.slope * access:.1f}")

    xs = np.linspace(df["Healthcare_Access_Rate"].min(),
                     df["Healthcare_Access_Rate"].max(), 100)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df["Healthcare_Access_Rate"], df[MOR], s=14, alpha=.45,
               color=VIO)
    ax.plot(xs, lr.intercept + lr.slope * xs, color=ROSE,
            label=f"Regression line (r = {lr.rvalue:.2f})")
    ax.set_xlabel("Healthcare Access Rate (%)")
    ax.set_ylabel("Cancer Mortality Rate")
    ax.set_title("Figure 8.5: Does better healthcare access go with "
                 "lower mortality?")
    ax.legend()
    save(fig, "fig8_5_access_vs_mortality.png")


def objective6(df):
    """Mortality across poverty quartiles (Kruskal-Wallis test)."""
    print("\nObjective 6: Mortality across poverty groups")
    df = df.copy()
    df["PQ"] = pd.qcut(df["Poverty_Rate"], 4,
                       labels=["Q1", "Q2", "Q3", "Q4"])
    medians = df.groupby("PQ", observed=True)[MOR].median()
    print("  Median mortality by poverty quartile: " +
          ", ".join(f"{q} {v:.1f}" for q, v in medians.items()))
    kw = stats.kruskal(*[d[MOR] for _, d in df.groupby("PQ", observed=True)])
    print(f"  Kruskal-Wallis H = {kw.statistic:.1f}, p = {kw.pvalue:.2e}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=df, x="PQ", y=MOR, hue="PQ",
                palette=[TEAL, VIO, "#f39c12", ROSE], legend=False, ax=ax)
    ax.set_xlabel("Poverty quartile (Q1 = lowest poverty)")
    ax.set_ylabel("Cancer Mortality Rate")
    ax.set_title("Figure 8.6: Does mortality vary with county poverty level?")
    save(fig, "fig8_6_poverty_quartiles.png")


def objective7(df):
    """Multivariate relationships: correlation heatmap and regression."""
    print("\nObjective 7: Risk factors and cancer outcomes")
    cols7 = FAC + F9
    corr = df[cols7].corr()
    print(f"  Mortality correlations: healthcare access "
          f"{corr.loc[MOR, 'Healthcare_Access_Rate']:.2f}, smoking "
          f"{corr.loc[MOR, 'Smoking_Rate']:.2f}, poverty "
          f"{corr.loc[MOR, 'Poverty_Rate']:.2f}, incidence "
          f"{corr.loc[MOR, 'Cancer_Incidence_Rate']:.2f}, prevalence "
          f"{corr.loc[MOR, 'Cancer_Prevalence_Rate']:.2f}, PM2.5 "
          f"{corr.loc[MOR, 'Air_Pollution_PM25']:.2f}")
    print(f"  Survival vs mortality r = "
          f"{corr.loc['Five_Year_Survival_Rate', MOR]:.2f}; income vs "
          f"healthcare access |r| = "
          f"{abs(corr.loc['Income_n', 'Healthcare_Access_Rate']):.2f}")

    # Multiple regression of mortality on the ten standardised factors,
    # so the coefficients are comparable.
    Z = StandardScaler().fit_transform(df[FAC])
    mr = LinearRegression().fit(Z, df[MOR])
    print(f"  Ten factors jointly explain R-squared = "
          f"{mr.score(Z, df[MOR]):.2f} of mortality variation")
    weights = sorted(zip(FAC, mr.coef_), key=lambda x: -abs(x[1]))
    print("  Largest standardised weights: " +
          ", ".join(f"{name} ({coef:+.1f})" for name, coef in weights[:2]))

    labels = [c.replace("_", " ").replace("Income n", "Income")
              for c in cols7]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="PuOr_r", center=0,
                vmin=-1, vmax=1, xticklabels=labels, yticklabels=labels,
                ax=ax)
    ax.set_title("Figure 8.7: How are risk factors and cancer outcomes "
                 "related?")
    save(fig, "fig8_7_correlation_heatmap.png")


def objective8(df):
    """County clustering by risk-factor profile (K-Means and PCA)."""
    print("\nObjective 8: Counties with similar risk-factor profiles")
    Z8 = StandardScaler().fit_transform(df[F8])
    sil = {k: silhouette_score(
        Z8, KMeans(k, n_init=20, random_state=42).fit_predict(Z8))
        for k in range(2, 8)}
    print("  Silhouette scores: " +
          ", ".join(f"k={k}: {v:.3f}" for k, v in sil.items()))
    best_k = max(sil, key=sil.get)
    print(f"  Best k = {best_k} (silhouette {sil[best_k]:.3f})")

    labels = KMeans(best_k, n_init=20, random_state=42).fit_predict(Z8)
    df = df.copy()
    df["Cluster"] = labels
    # Number clusters by rising mean mortality for a stable description.
    order = df.groupby("Cluster")[MOR].mean().sort_values().index
    rename = {old: i + 1 for i, old in enumerate(order)}
    df["Cluster"] = df["Cluster"].map(rename)
    for cluster, group in df.groupby("Cluster"):
        print(f"  Cluster {cluster}: {len(group)} counties, mean mortality "
              f"{group[MOR].mean():.1f}, mean poverty "
              f"{group.Poverty_Rate.mean():.1f}%, mean healthcare access "
              f"{group.Healthcare_Access_Rate.mean():.1f}%")

    # PCA reduces the eight features to two axes for plotting.
    pca = PCA(2).fit(Z8)
    points = pca.transform(Z8)
    print(f"  PCA variance explained: "
          f"{pca.explained_variance_ratio_.sum() * 100:.1f}% (2 components)")
    fig, ax = plt.subplots(figsize=(7, 5))
    for cluster, colour in zip(sorted(df.Cluster.unique()), [TEAL, ROSE]):
        mask = df.Cluster == cluster
        ax.scatter(points[mask, 0], points[mask, 1], s=16, alpha=.6,
                   color=colour, label=f"Cluster {cluster}")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("Figure 8.8: Which counties share similar risk-factor "
                 "profiles?")
    ax.legend()
    save(fig, "fig8_8_clusters_pca.png")


def objective9(df):
    """Anomaly detection with Isolation Forest."""
    print("\nObjective 9: Counties with unusual cancer statistics")
    Z9 = StandardScaler().fit_transform(df[F9])
    iso = IsolationForest(n_estimators=500, contamination=.03,
                          random_state=42).fit(Z9)
    df = df.copy()
    df["an"] = iso.predict(Z9) == -1
    df["anomaly_score"] = -iso.score_samples(Z9)
    flagged = df[df.an]
    print(f"  Flagged {len(flagged)} of {len(df)} counties "
          f"({len(flagged) / len(df) * 100:.1f}%)")
    top = flagged.sort_values("anomaly_score", ascending=False).iloc[0]
    print(f"  Highest anomaly score: {top.Label} "
          f"(incidence {top.Cancer_Incidence_Rate:.1f}, "
          f"mortality {top[MOR]:.1f})")
    print(f"  {(flagged[MOR] > df[MOR].mean()).sum()} flagged counties are "
          f"above mean mortality, "
          f"{(flagged[MOR] < df[MOR].mean()).sum()} below it")
    # Compare with a simple |z| > 3 rule on the same four outcomes.
    z = (df[F9] - df[F9].mean()) / df[F9].std()
    z_rule = (z.abs() > 3).any(axis=1)
    print(f"  |z| > 3 rule flags {int(z_rule.sum())} counties; "
          f"{int((df.an & z_rule).sum())} are also flagged by the model")
    print(f"  Mean survival: flagged "
          f"{flagged.Five_Year_Survival_Rate.mean():.1f}% vs normal "
          f"{df[~df.an].Five_Year_Survival_Rate.mean():.1f}%")

    fig, ax = plt.subplots(figsize=(7, 5))
    normal = df[~df.an]
    ax.scatter(normal.Cancer_Incidence_Rate, normal[MOR], s=16, alpha=.45,
               color=TEAL, label="Normal")
    ax.scatter(flagged.Cancer_Incidence_Rate, flagged[MOR], s=45,
               color=ROSE, label="Flagged as unusual")
    ax.set_xlabel("Cancer Incidence Rate")
    ax.set_ylabel("Cancer Mortality Rate")
    ax.set_title("Figure 8.9: Which counties have unusual cancer statistics?")
    ax.legend()
    save(fig, "fig8_9_anomalies.png")


def burden_index(df, weights):
    """Cancer Burden Index: winsorise (5-95%), min-max scale to 0-1,
    invert survival (higher survival is better), weighted sum x 100."""
    total = 0
    for column, weight in weights.items():
        x = df[column].clip(df[column].quantile(.05),
                             df[column].quantile(.95))
        x = (x - x.min()) / (x.max() - x.min())
        if column == "Five_Year_Survival_Rate":
            x = 1 - x  # higher survival means lower burden
        total = total + weight * x
    return 100 * total


def objective10(df):
    """Composite Cancer Burden Index and weight sensitivity."""
    print("\nObjective 10: Cancer Burden Index")
    base_weights = {"Cancer_Incidence_Rate": 0.25, MOR: 0.35,
                    "Cancer_Prevalence_Rate": 0.15,
                    "Five_Year_Survival_Rate": 0.25}
    df = df.copy()
    df["CBI"] = burden_index(df, base_weights)
    ranked = df.sort_values("CBI", ascending=False)
    print("  Highest burden: " + ", ".join(
        f"{r.Label} ({r.CBI:.1f})" for r in ranked.head(3).itertuples()))
    print(f"  Lowest burden: {ranked.iloc[-1].Label} "
          f"({ranked.iloc[-1].CBI:.1f})")

    # Sensitivity: compare rankings under alternative weightings using
    # Spearman correlation and overlap of the top-20 lists.
    alternatives = {
        "equal weights": {c: 0.25 for c in F9},
        "outcome-heavy": {"Cancer_Incidence_Rate": 0.15, MOR: 0.40,
                          "Cancer_Prevalence_Rate": 0.15,
                          "Five_Year_Survival_Rate": 0.30},
    }
    top20 = set(ranked.head(20).index)
    for name, weights in alternatives.items():
        alt = burden_index(df, weights)
        rho = stats.spearmanr(df["CBI"], alt).statistic
        overlap = len(top20 & set(alt.nlargest(20).index))
        print(f"  {name}: Spearman rho = {rho:.3f}, "
              f"top-20 overlap = {overlap} counties")

    # State comparison keeps states with at least 10 counties.
    states = df.groupby("ST")["CBI"].agg(["mean", "count"])
    states = states[states["count"] >= 10].sort_values("mean",
                                                        ascending=False)
    print(f"  State mean index: highest {states.index[0]} "
          f"({states['mean'].iloc[0]:.1f}), lowest {states.index[-1]} "
          f"({states['mean'].iloc[-1]:.1f})")
    risk_means = df.groupby("Cancer_Risk_Level")["CBI"].mean()
    print("  Mean index by given risk level: " + ", ".join(
        f"{level} {risk_means[level]:.1f}"
        for level in ["High", "Medium", "Low"]))

    sel = pd.concat([ranked.tail(10), ranked.head(10)]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    colours = [ROSE if v >= ranked.head(10)["CBI"].min() else TEAL
               for v in sel["CBI"]]
    ax.barh(sel.Label, sel["CBI"], color=colours)
    ax.set_xlabel("Cancer Burden Index (0-100)")
    ax.set_title("Figure 8.10: Which counties carry the heaviest overall "
                 "cancer burden?")
    save(fig, "fig8_10_burden_index.png")


def main():
    _, df, rep = load_clean()
    print("Cancer - County Level Data Analysis and Visualization")
    print(f"Loaded {rep['rows']} counties, {rep['cols']} attributes, "
          f"{rep['missing']} missing cells, {rep['dup_rows']} duplicates.")
    objective1(df, rep)
    objective2(df)
    objective3(df)
    objective4(df)
    objective5(df)
    objective6(df)
    objective7(df)
    objective8(df)
    objective9(df)
    objective10(df)
    print("\nAll ten objectives complete. Charts are in the outputs/ folder.")


if __name__ == "__main__":
    main()
