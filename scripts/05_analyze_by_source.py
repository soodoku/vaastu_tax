#!/usr/bin/env python3
"""Run hedonic regressions by source + aggregate estimate.

Outputs:
- tabs/tab_by_source_coefs.tex - Vaastu coefficient by source
- tabs/tab_aggregate_coef.tex - Pooled estimate
- figs/coef_by_source.png - Forest plot of source-specific estimates
- data/derived/regression_results.json - Full regression results

Usage
-----
python scripts/05_analyze_by_source.py
python scripts/05_analyze_by_source.py --export-dir exports/dataverse_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:
    print("numpy and pandas required: pip install numpy pandas")
    sys.exit(1)

try:
    import statsmodels.formula.api as smf
except ImportError:
    print("statsmodels required: pip install statsmodels")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


SOURCES = ("campusx", "magicbricks", "housingcom")


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_magicbricks_data() -> pd.DataFrame:
    """Load magicbricks data from parquet files."""
    root = project_root()
    mb_dir = root / "data" / "raw" / "magicbricks"
    all_data = []

    for city_dir in mb_dir.iterdir():
        if not city_dir.is_dir():
            continue
        parquet_path = city_dir / "parsed_listings.parquet"
        if not parquet_path.exists():
            continue
        df = pd.read_parquet(parquet_path)
        if len(df) < 10:
            continue
        df["city"] = city_dir.name
        all_data.append(df)

    if not all_data:
        return pd.DataFrame()

    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.drop_duplicates(subset=["property_id"])
    if "transaction_type" in combined.columns:
        n_before = len(combined)
        combined = combined[combined["transaction_type"] == "sale"]
        n_filtered = n_before - len(combined)
        if n_filtered > 0:
            print(f"  (filtered {n_filtered} rental listings)")
    combined["source"] = "magicbricks"
    return combined


def load_housingcom_data() -> pd.DataFrame:
    """Load housingcom data from CSV files."""
    root = project_root()
    hc_dir = root / "data" / "raw" / "housingcom"
    all_data = []

    for city_dir in hc_dir.iterdir():
        if not city_dir.is_dir():
            continue
        csv_path = city_dir / "parsed_listings.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        if len(df) < 10:
            continue
        df["city"] = city_dir.name
        all_data.append(df)

    if not all_data:
        return pd.DataFrame()

    combined = pd.concat(all_data, ignore_index=True)
    combined["source"] = "housingcom"
    return combined


def load_magicbricks_from_export(export_dir: Path) -> pd.DataFrame:
    """Load magicbricks data from consolidated export file."""
    parquet_path = export_dir / "magicbricks_listings.parquet"
    if not parquet_path.exists():
        parquet_path = export_dir / "parsed" / "magicbricks_listings.parquet"
    if not parquet_path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(parquet_path)
    if "transaction_type" in df.columns:
        n_before = len(df)
        df = df[df["transaction_type"] == "sale"]
        n_filtered = n_before - len(df)
        if n_filtered > 0:
            print(f"  (filtered {n_filtered} rental listings)")
    df["source"] = "magicbricks"
    if "locality" in df.columns and "sector" not in df.columns:
        df["sector"] = df["locality"]
    return df


def load_housingcom_from_export(export_dir: Path) -> pd.DataFrame:
    """Load housingcom data from consolidated export file."""
    parquet_path = export_dir / "housingcom_listings.parquet"
    if not parquet_path.exists():
        parquet_path = export_dir / "parsed" / "housingcom_listings.parquet"
    if not parquet_path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(parquet_path)
    df["source"] = "housingcom"
    if "locality_line" in df.columns and "sector" not in df.columns:
        df["sector"] = df["locality_line"]
    return df


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare data for regression analysis with quality filters."""
    df = df.copy()
    n_start = len(df)

    df["price_crore"] = pd.to_numeric(df["price_crore"], errors="coerce")
    df["builtup_area_sqft"] = pd.to_numeric(df["builtup_area_sqft"], errors="coerce")
    df = df[(df["price_crore"] >= 0.1) & (df["price_crore"] <= 100)]

    df["bhk"] = pd.to_numeric(df["bhk"], errors="coerce")
    df = df[(df["bhk"] >= 1) & (df["bhk"] <= 10)]

    df["price_per_sqft"] = (df["price_crore"] * 1e7) / df["builtup_area_sqft"]
    n_before_ppsf = len(df)
    df = df[
        (df["price_per_sqft"].isna())
        | ((df["price_per_sqft"] >= 1000) & (df["price_per_sqft"] <= 100000))
    ]
    n_ppsf_filtered = n_before_ppsf - len(df)
    if n_ppsf_filtered > 0:
        print(f"  (filtered {n_ppsf_filtered} rows with outlier price/sqft)")

    df["ln_price"] = np.log(df["price_crore"])
    df["ln_area"] = np.log(df["builtup_area_sqft"].replace(0, np.nan))
    df["bathrooms"] = pd.to_numeric(df["bathrooms"], errors="coerce")
    df["balconies"] = pd.to_numeric(df["balconies"], errors="coerce")

    df["floor"] = np.nan
    for field in ("floor_number", "floor_no"):
        if field in df:
            df["floor"] = df["floor"].fillna(pd.to_numeric(df[field], errors="coerce"))

    if "property_age" in df.columns:
        age_map = {
            "New Construction": 0,
            "Under Construction": 0,
            "Less than 5 years": 2,
            "5 to 10 years": 7,
            "10 to 15 years": 12,
            "15 to 20 years": 17,
            "More than 20 years": 25,
            "Above 20 years": 25,
        }
        df["age"] = df["property_age"].map(age_map)
    else:
        df["age"] = np.nan

    if "total_floors" in df.columns:
        df["total_floors"] = pd.to_numeric(df["total_floors"], errors="coerce")

    if "possession_status" in df.columns:
        df["ready_to_move"] = (
            df["possession_status"]
            .str.lower()
            .str.contains("ready|immediate", na=False)
            .astype(int)
        )

    n_end = len(df)
    if n_start - n_end > 0:
        print(f"  (filtered {n_start - n_end} rows across all quality filters)")

    return df


def create_feature_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """Create dummy variables from comma-separated feature codes."""
    if "features" not in df.columns:
        return df
    df = df.copy()
    all_codes = set()
    for features in df["features"].dropna():
        for code in str(features).split(","):
            code = code.strip()
            if code.isdigit():
                all_codes.add(int(code))
    for code in sorted(all_codes):
        col_name = f"feat_{code}"
        df[col_name] = (
            df["features"]
            .fillna("")
            .apply(
                lambda x, c=code: (
                    1 if str(c) in [s.strip() for s in str(x).split(",")] else 0
                )
            )
        )
    return df


def run_regression(df: pd.DataFrame, formula: str, source_name: str) -> dict | None:
    """Run OLS regression and return results."""
    work_df = df.dropna(subset=["ln_price", "vaastu_mentioned"])
    formula_vars = (
        formula.replace("ln_price ~ ", "")
        .replace(" + ", " ")
        .replace("C(", " ")
        .replace(")", " ")
        .split()
    )
    for var in formula_vars:
        if var in work_df.columns:
            work_df = work_df.dropna(subset=[var])

    if len(work_df) < 30:
        return None

    try:
        model = smf.ols(formula, data=work_df).fit()
    except Exception as e:
        print(f"  Regression failed for {source_name}: {e}")
        return None

    if "vaastu_mentioned" not in model.params.index:
        return None

    coef = model.params["vaastu_mentioned"]
    se = model.bse["vaastu_mentioned"]
    ci_low, ci_high = model.conf_int().loc["vaastu_mentioned"]
    pval = model.pvalues["vaastu_mentioned"]

    pct_effect = (np.exp(coef) - 1) * 100
    pct_ci_low = (np.exp(ci_low) - 1) * 100
    pct_ci_high = (np.exp(ci_high) - 1) * 100

    return {
        "source": source_name,
        "n": len(work_df),
        "coef": float(coef),
        "se": float(se),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "pval": float(pval),
        "pct_effect": float(pct_effect),
        "pct_ci_low": float(pct_ci_low),
        "pct_ci_high": float(pct_ci_high),
        "r2": float(model.rsquared),
        "r2_adj": float(model.rsquared_adj),
        "formula": formula,
    }


def within_location(df: pd.DataFrame, keys: list[str], label: str) -> dict:
    """Absorb thousands of location indicators without a dense dummy matrix."""
    cols = ["ln_price", "vaastu_mentioned", "bhk", "ln_area", "bathrooms"]
    sample = df.dropna(subset=keys + cols)
    groups = sample.groupby(keys).ngroup()
    x = sample[cols].astype(float)
    x = x - x.groupby(groups).transform("mean")
    formula = "ln_price ~ 0 + vaastu_mentioned + bhk + ln_area + bathrooms"
    model = smf.ols(formula, data=x).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    term = "vaastu_mentioned"
    low, high = model.conf_int().loc[term]
    coef = model.params[term]
    return dict(
        source="magicbricks",
        spec_name=label,
        n=len(sample),
        groups=groups.nunique(),
        coef=float(coef),
        se=float(model.bse[term]),
        pval=float(model.pvalues[term]),
        ci_low=float(low),
        ci_high=float(high),
        pct_effect=float(100 * np.expm1(coef)),
        pct_ci_low=float(100 * np.expm1(low)),
        pct_ci_high=float(100 * np.expm1(high)),
        formula=formula,
        cluster_keys=keys,
        within_r2=float(model.rsquared),
    )


def run_source_analysis(df: pd.DataFrame, source_name: str) -> list[dict]:
    """Run multiple regression specifications for a single source.

    FE structure per manuscript:
    - campusx: sector FE (single city, Gurgaon)
    - magicbricks: city FE
    - housingcom: city FE
    """
    results = []
    source_df = prepare_data(df)
    source_df = create_feature_dummies(source_df)

    has_price = source_df["ln_price"].notna().sum() > 100
    has_area = source_df["ln_area"].notna().sum() > 100
    has_bhk = source_df["bhk"].notna().sum() > 100
    has_bath = source_df["bathrooms"].notna().sum() > 100
    has_balconies = source_df["balconies"].notna().sum() > 50
    has_floor = source_df["floor"].notna().sum() > 50
    has_age = source_df["age"].notna().sum() > 50
    has_facing = ("facing" in source_df.columns) and (
        source_df["facing"].notna().sum() > 50
    )
    has_furnishing = ("furnishing" in source_df.columns) and (
        source_df["furnishing"].notna().sum() > 50
    )
    has_sector = ("sector" in source_df.columns) and (
        source_df["sector"].notna().sum() > 50
    )
    has_city = ("city" in source_df.columns) and (source_df["city"].nunique() > 1)
    has_locality = ("locality" in source_df.columns) and (
        source_df["locality"].nunique() > 10
    )
    has_seller_type = ("seller_type" in source_df.columns) and (
        source_df["seller_type"].notna().sum() > 50
    )
    has_total_floors = ("total_floors" in source_df.columns) and (
        source_df["total_floors"].notna().sum() > 50
    )
    has_ready_to_move = ("ready_to_move" in source_df.columns) and (
        source_df["ready_to_move"].notna().sum() > 50
    )

    use_sector_fe = source_name == "campusx" and has_sector
    use_city_fe = source_name in ("magicbricks", "housingcom") and has_city

    if not has_price:
        print(f"  {source_name}: insufficient price data, skipping")
        return results

    specs = []
    specs.append(("raw", "ln_price ~ vaastu_mentioned"))

    if has_bhk:
        specs.append(("+ bhk", "ln_price ~ vaastu_mentioned + bhk"))
        if has_area:
            specs.append(
                ("+ bhk + area", "ln_price ~ vaastu_mentioned + bhk + ln_area")
            )
            if has_bath:
                base_struct = "ln_price ~ vaastu_mentioned + bhk + ln_area + bathrooms"
                specs.append(("+ structural", base_struct))

                controls = ["bathrooms"]
                if has_balconies:
                    controls.append("balconies")
                if has_floor:
                    controls.append("floor")
                if has_age:
                    controls.append("age")
                if has_facing:
                    controls.append("C(facing)")
                if has_furnishing:
                    controls.append("C(furnishing)")
                if has_total_floors:
                    controls.append("total_floors")
                if has_ready_to_move:
                    controls.append("ready_to_move")
                if has_seller_type:
                    controls.append("C(seller_type)")

                if len(controls) > 1:
                    full_controls = " + ".join(controls)
                    specs.append(
                        (
                            "+ full controls",
                            f"ln_price ~ vaastu_mentioned + bhk + ln_area + {full_controls}",
                        )
                    )

    if use_sector_fe:
        base = (
            "ln_price ~ vaastu_mentioned + bhk + ln_area + bathrooms"
            if (has_bhk and has_area and has_bath)
            else "ln_price ~ vaastu_mentioned + bhk"
            if has_bhk
            else "ln_price ~ vaastu_mentioned"
        )
        specs.append(("+ sector FE", f"{base} + C(sector)"))
    elif use_city_fe:
        base = (
            "ln_price ~ vaastu_mentioned + bhk + ln_area + bathrooms"
            if (has_bhk and has_area and has_bath)
            else "ln_price ~ vaastu_mentioned + bhk"
            if has_bhk
            else "ln_price ~ vaastu_mentioned"
        )
        specs.append(("+ city FE", f"{base} + C(city)"))

    feat_cols = [c for c in source_df.columns if c.startswith("feat_")]
    if feat_cols and has_bhk and has_area:
        feat_formula = " + ".join(feat_cols)
        specs.append(
            (
                "+ features",
                f"ln_price ~ vaastu_mentioned + bhk + ln_area + {feat_formula}",
            )
        )

    for spec_name, formula in specs:
        result = run_regression(source_df, formula, source_name)
        if result:
            result["spec_name"] = spec_name
            results.append(result)
            print(f"    {spec_name}: coef={result['coef']:.4f}, n={result['n']}")

    if source_name == "magicbricks" and has_city and has_area and has_bath and has_bhk:
        if has_locality:
            results.append(
                within_location(source_df, ["city", "locality"], "+ locality FE")
            )
        if "project_id" in source_df and source_df.project_id.nunique() > 1:
            results.append(
                within_location(source_df, ["city", "project_id"], "+ project FE")
            )
    return results


def run_aggregate_analysis(df: pd.DataFrame) -> list[dict]:
    """Run pooled analysis with source fixed effects."""
    results = []
    agg_df = prepare_data(df[df.source.isin(SOURCES)])
    agg_df["city"] = agg_df.city.str.strip().str.casefold()

    specs = [
        ("pooled_raw", "ln_price ~ vaastu_mentioned"),
        ("pooled_bhk", "ln_price ~ vaastu_mentioned + bhk"),
        ("pooled_city_fe", "ln_price ~ vaastu_mentioned + bhk + C(city)"),
        ("pooled_source_fe", "ln_price ~ vaastu_mentioned + bhk + C(source)"),
        (
            "pooled_city_source_fe",
            "ln_price ~ vaastu_mentioned + bhk + C(city) + C(source)",
        ),
    ]

    for spec_name, formula in specs:
        result = run_regression(agg_df, formula, "aggregate")
        if result:
            result["spec_name"] = spec_name
            results.append(result)
            print(f"  {spec_name}: coef={result['coef']:.4f}, n={result['n']}")

    return results


def generate_latex_table(results: list[dict], output_path: Path, title: str) -> None:
    """Generate LaTeX table from regression results."""
    if not results:
        raise ValueError(f"No estimates for {title}")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{title}}}",
        r"\label{tab:by-source}"
        if results[0]["source"] != "aggregate"
        else r"\label{tab:aggregate}",
        r"\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Source & Spec & N & Coef & SE & 95\% CI & \% gap \\",
        r"\midrule",
    ]

    for r in results:
        ci = f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        pct = f"{r['pct_effect']:.1f}\\%"
        stars = ""
        if r["pval"] < 0.01:
            stars = "***"
        elif r["pval"] < 0.05:
            stars = "**"
        elif r["pval"] < 0.1:
            stars = "*"

        spec = r.get("spec_name", "").replace("_", " ")
        lines.append(
            f"{r['source']} & {spec} & {r['n']:,} & "
            f"{r['coef']:.4f}{stars} & ({r['se']:.4f}) & {ci} & {pct} \\\\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\smallskip\begin{minipage}{0.95\linewidth}\footnotesize",
            r"Dependent variable: log asking price in crore. Intervals are in log points. The last column gives $100(\exp(\hat\beta)-1)$. "
            r"$^*p<0.1$, $^{**}p<0.05$, $^{***}p<0.01$.",
            r"Standard errors are conventional except for locality and project models, clustered at the corresponding level within city."
            if results[0]["source"] != "aggregate"
            else r"Standard errors are conventional. All adjusted models include BHK.",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))


def write_source_macros(results: list[dict], path: Path) -> None:
    lines = []
    for row in results:
        name = {
            "+ sector FE": "Adjusted",
            "+ city FE": "Adjusted",
            "raw": "Raw",
            "+ locality FE": "Locality",
            "+ project FE": "Project",
        }.get(row["spec_name"])
        if name:
            prefix = row["source"].capitalize() + name
            lines.append(rf"\newcommand{{\{prefix}N}}{{{row['n']:,}}}")
            lines.append(rf"\newcommand{{\{prefix}Pct}}{{{row['pct_effect']:.1f}\%}}")
    path.write_text("\n".join(lines) + "\n")


def generate_forest_plot(results: list[dict], output_path: Path) -> None:
    """Generate forest plot of coefficients by source."""
    if plt is None:
        print("  matplotlib not available, skipping forest plot")
        return

    main_results = [
        r for r in results if r["spec_name"] in {"+ sector FE", "+ city FE"}
    ]

    if not main_results:
        print("  No results for forest plot")
        return

    fig, ax = plt.subplots(figsize=(8, 4 + len(main_results) * 0.3))

    y_positions = range(len(main_results))
    labels = [f"{r['source']} (n={r['n']:,})" for r in main_results]
    coefs = [r["coef"] for r in main_results]
    ci_lows = [r["ci_low"] for r in main_results]
    ci_highs = [r["ci_high"] for r in main_results]

    ax.errorbar(
        coefs,
        y_positions,
        xerr=[
            [c - ci_low for c, ci_low in zip(coefs, ci_lows)],
            [h - c for c, h in zip(coefs, ci_highs)],
        ],
        fmt="o",
        capsize=5,
        capthick=2,
        markersize=8,
        color="steelblue",
    )

    ax.axvline(x=0, color="gray", linestyle="--", linewidth=1)
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Vaastu Coefficient (log points)")
    ax.set_title("Vaastu Premium by Source")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hedonic regressions by source")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path("data/v1"),
        help="Load from consolidated export files instead of per-city files",
    )
    args = parser.parse_args()

    root = project_root()
    derived_dir = root / "data" / "derived"
    tex_dir = root / "tabs"
    figs_dir = root / "figs"

    csv_path = derived_dir / "all_99acres_vaastu.csv"
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Run 03_extract_vaastu.py first.")
        sys.exit(1)

    print("Loading 99acres data...")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  99acres: {len(df)} rows")

    if args.export_dir:
        export_dir = (
            args.export_dir if args.export_dir.is_absolute() else root / args.export_dir
        )
        print(f"Loading from export directory: {export_dir}")

        print("Loading magicbricks data from export...")
        mb_df = load_magicbricks_from_export(export_dir)
        if len(mb_df) > 0:
            print(f"  magicbricks: {len(mb_df)} rows")
            df = pd.concat([df, mb_df], ignore_index=True)
        else:
            print("  magicbricks: no data found in export")

        print("Loading housingcom data from export...")
        hc_df = load_housingcom_from_export(export_dir)
        if len(hc_df) > 0:
            print(f"  housingcom: {len(hc_df)} rows")
            df = pd.concat([df, hc_df], ignore_index=True)
        else:
            print("  housingcom: no data found in export")
    else:
        print("Loading magicbricks data...")
        mb_df = load_magicbricks_data()
        if len(mb_df) > 0:
            print(f"  magicbricks: {len(mb_df)} rows")
            df = pd.concat([df, mb_df], ignore_index=True)
        else:
            print("  magicbricks: no data found")

        print("Loading housingcom data...")
        hc_df = load_housingcom_data()
        if len(hc_df) > 0:
            print(f"  housingcom: {len(hc_df)} rows")
            df = pd.concat([df, hc_df], ignore_index=True)
        else:
            print("  housingcom: no data found")

    print(f"  Total: {len(df)} rows")

    all_results = []

    print("\n=== Source-Specific Analysis ===")

    for source in df["source"].unique():
        if source not in SOURCES:
            print(f"\n{source}: excluded from analysis")
            continue
        source_df = df[df["source"] == source]
        if len(source_df) < 100:
            print(f"\n{source}: n={len(source_df)} (too small, skipping)")
            continue

        print(f"\n{source} (n={len(source_df)}):")
        results = run_source_analysis(source_df, source)
        all_results.extend(results)

    print("\n=== Aggregate Analysis ===")
    agg_results = run_aggregate_analysis(df)
    all_results.extend(agg_results)

    source_results = [r for r in all_results if r["source"] != "aggregate"]
    agg_only = [r for r in all_results if r["source"] == "aggregate"]

    print("\nGenerating outputs...")
    generate_latex_table(
        source_results, tex_dir / "tab_by_source_coefs.tex", "Vaastu Premium by Source"
    )
    generate_latex_table(
        agg_only, tex_dir / "tab_aggregate_coef.tex", "Aggregate Vaastu Premium"
    )
    write_source_macros(source_results, tex_dir / "source_macros.tex")
    generate_forest_plot(source_results, figs_dir / "coef_by_source.png")

    output = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "results": all_results,
    }
    results_path = derived_dir / "regression_results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)

    print("\nOutputs:")
    print(f"  {tex_dir / 'tab_by_source_coefs.tex'}")
    print(f"  {tex_dir / 'tab_aggregate_coef.tex'}")
    print(f"  {figs_dir / 'coef_by_source.png'}")
    print(f"  {results_path}")

    print("\n=== Summary ===")
    for r in all_results:
        if r.get("spec_name") and ("FE" in r["spec_name"] or r["spec_name"] == "+ bhk"):
            print(
                f"  {r['source']} ({r['spec_name']}): {r['pct_effect']:+.1f}% [{r['pct_ci_low']:.1f}, {r['pct_ci_high']:.1f}]"
            )


if __name__ == "__main__":
    main()
