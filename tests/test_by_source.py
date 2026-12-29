import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

analysis = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/05_analyze_by_source.py")
)


def listings():
    rng = np.random.default_rng(42)
    n = 160
    return pd.DataFrame(
        dict(
            source=np.repeat(
                [
                    "magicbricks",
                    "campusx",
                    "housingcom",
                    "kaggle_arvanshul",
                    "our_scraper",
                ],
                32,
            ),
            city=np.tile(["Gurgaon", "gurgaon", "Pune", "pune"], 40),
            locality=np.tile(["Center", "North"], 80),
            price_crore=rng.uniform(1, 2, n),
            builtup_area_sqft=rng.uniform(900, 1300, n),
            vaastu_mentioned=rng.integers(0, 2, n),
            bhk=rng.integers(1, 5, n),
            bathrooms=rng.integers(1, 4, n),
            balconies=1,
            floor_no=3,
            floor_number=np.nan,
        )
    )


def test_pool_matches_reported_sources_and_city_spelling():
    d = listings()
    pooled = analysis["run_aggregate_analysis"](d)
    expected = d.iloc[:96].copy()
    expected["city"] = expected.city.str.lower()
    fit = smf.ols(
        "np.log(price_crore)~vaastu_mentioned+bhk+C(city)+C(source)", expected
    ).fit()
    assert all(r["n"] == 96 for r in pooled)
    assert pooled[-1]["coef"] == pytest.approx(fit.params.vaastu_mentioned)


def test_floor_uses_source_column_after_concatenation():
    assert analysis["prepare_data"](listings()).floor.eq(3).all()


def test_nested_locations_match_explicit_dummies():
    d = analysis["prepare_data"](listings())
    d["city"] = d.city.str.lower()
    d["locality"] = np.tile(["Center", "North", "Center", "North"], 40)
    d.loc[0, "locality"] = None
    r = analysis["within_location"](d, ["city", "locality"], "+ locality FE")
    m = smf.ols(
        "ln_price~vaastu_mentioned+bhk+ln_area+bathrooms+C(city):C(locality)", d
    ).fit()
    assert r["n"] == 159
    assert r["groups"] == 4
    assert r["coef"] == pytest.approx(m.params.vaastu_mentioned)
    assert r["ci_low"] < r["coef"] < r["ci_high"]


def test_source_macros_follow_estimates(tmp_path):
    path = tmp_path / "source_macros.tex"
    analysis["write_source_macros"](
        [dict(source="campusx", spec_name="+ sector FE", n=3173, pct_effect=2.029)],
        path,
    )
    assert path.read_text().splitlines() == [
        r"\newcommand{\CampusxAdjustedN}{3,173}",
        r"\newcommand{\CampusxAdjustedPct}{2.0\%}",
    ]
