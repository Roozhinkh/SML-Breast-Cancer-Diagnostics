from __future__ import annotations
import os 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .utils import ensure_dir, get_feature_lists, compute_cramers_v_matrix

plt.rcParams["figure.figsize"] = (8, 5)
plt.rcParams["axes.grid"] = True

def _save(figpath: str):
    plt.tight_layout()
    plt.savefig(figpath, bbox_inches="tight", dpi=150)
    plt.close()

def generate_eda(df: pd.DataFrame, target: str, outdir: str, max_plots_per_type: int = 40) -> None:
    """
    Skapar EDA-output:
      - head/tail, dtypes, describe
      - missingness-tabell + stapelplot
      - histogram (numeriska), barplots (kategoriska)
      - korrelationsvärmekarta (numeriska)
      - Cramér’s V-värmekarta (kategoriska)
      - targetdistribution
    """
    ensure_dir(outdir)

    df.head(20).to_csv(os.path.join(outdir, "head.csv"), index=False)
    df.tail(20).to_csv(os.path.join(outdir, "tail.csv"), index=False)

    dtypes = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str)})
    dtypes.to_csv(os.path.join(outdir, "dtypes.csv"), index=False)

    df.describe(include="all").T.to_csv(os.path.join(outdir, "describe_all.csv"))

    miss = df.isna().mean().sort_values(ascending=False)
    miss.to_csv(os.path.join(outdir, "missing_fraction.csv"))
    plt.figure()
    miss.head(50).plot(kind="bar")
    plt.title("Missing fraction per column (top 50)")
    _save(os.path.join(outdir, "missing_fraction_top50.png"))

    numeric_features, categorical_features = get_feature_lists(df, target)

    for i, col in enumerate(numeric_features[:max_plots_per_type]):
        plt.figure()
        df[col].hist(bins=30)
        plt.title(f"Histogram – {col}")
        _save(os.path.join(outdir, f"hist_{i:02d}_{col}.png"))

    for i, col in enumerate(categorical_features[:max_plots_per_type]):
        plt.figure()
        vc = df[col].astype("object").value_counts(dropna=False).head(20)
        vc.plot(kind="bar")
        plt.title(f"Bar – {col} (top 20)")
        _save(os.path.join(outdir, f"bar_{i:02d}_{col}.png"))

    if len(numeric_features) >= 2:
        plt.figure(figsize=(10, 8))
        corr = df[numeric_features].corr(numeric_only=True)
        sns.heatmap(corr, annot=False, cmap="vlag", center=0)
        plt.title("Pearson correlation (numeric features)")
        _save(os.path.join(outdir, "corr_numeric_heatmap.png"))

    if 2 <= len(categorical_features) <= 30:
        plt.figure(figsize=(10, 8))
        m = compute_cramers_v_matrix(df, categorical_features)
        sns.heatmap(m.astype(float), annot=False, vmin=0, vmax=1, cmap="viridis")
        plt.title("Cramér's V (categorical associations)")
        _save(os.path.join(outdir, "cramers_v_heatmap.png"))

    if target in df.columns:
        plt.figure()
        if target in numeric_features:
            df[target].hist(bins=30)
            plt.title(f"Target distribution (numeric) – {target}")
        else:
            df[target].astype("object").value_counts(dropna=False).plot(kind="bar")
            plt.title(f"Target distribution (categorical) – {target}")
        _save(os.path.join(outdir, f"target_distribution_{target}.png"))

