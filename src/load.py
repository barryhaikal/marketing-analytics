"""Load and clean Dataset_A (Project 1: video ad timing & performance).

Usage:
    from src.load import load_data
    df = load_data()          # cleaned, analysis-ready frame (223 rows)

Conventions
- Raw columns keep their original names. Derived columns are lower_snake_case.
- YES/NO columns become 0/1 integers (blank sequence flags stay NaN).
- Nothing in dataset/ is modified.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "Dataset_A.xlsx"

OUTCOMES = ["CTR", "Conversion_Rate"]
SECONDARY_OUTCOMES = ["Engagement_Rate", "Full_Play_Rate", "Page_Product_View_Rate"]

YES_NO_COLS = [
    "Everyday_Scene", "Standard_Product_Placement", "Tutorial_Format", "Direct_To_Camera",
    "UGC_Style", "Storytelling", "Problem_Solution", "Offer_Present", "Social_Proof_Present",
    "Testimonial_Present", "Promise_With_Proof", "Demo_Before_Explanation", "Demo_Before_CTA",
    "Brand_First_3s", "Value_First_3s", "Demo_First_3s", "CTA_First_3s", "Value_Present",
    "CTA_Present",
]

# Timing strategies (when the first value message lands).
STRATEGY_ORDER = ["Value-first (<=3s)", "Early build-up", "Late reveal", "No timed value"]
LATE_REVEAL_CUTOFF = 0.33  # value after first third of the video = "late reveal"

HOOK_GROUPS = {
    "QUESTION": "Question",
    "PROBLEM": "Problem",
    "STORY": "Narrative",
    "SOCIAL_SCENE": "Narrative",
    "CURIOSITY_SURPRISE": "Curiosity",
    "DIRECT_CLAIM": "Direct",
    "PRODUCT_FIRST": "Direct",
    "RESULT_FIRST": "Direct",
    "OFFER": "Direct",
    "OTHER": "Direct",
}


def load_legend(path: Path = DATA_PATH) -> pd.DataFrame:
    """Variable dictionary (sheet 'legenda')."""
    leg = pd.read_excel(path, sheet_name="legenda")
    leg.columns = ["variable", "description", "values"]
    return leg


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name="Coded Data")


def _strategy(row) -> str:
    if pd.isna(row["Value_Timing_Rel"]) or row["Value_Present"] == 0:
        return "No timed value"
    if row["Value_First_3s"] == 1:
        return "Value-first (<=3s)"
    if row["Value_Timing_Rel"] <= LATE_REVEAL_CUTOFF:
        return "Early build-up"
    return "Late reveal"


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()

    for c in YES_NO_COLS:
        df[c] = df[c].map({"YES": 1, "NO": 0}).astype("Float64")
    # Non-sequence flags have no blanks -> plain ints
    for c in YES_NO_COLS:
        if df[c].notna().all():
            df[c] = df[c].astype(int)
        else:
            df[c] = df[c].astype(float)

    df["Brand_ID"] = pd.Categorical(df["Brand_ID"], sorted(df["Brand_ID"].unique()))

    # --- Outcomes -----------------------------------------------------------
    df["impressions"] = df["Clicks"] / df["CTR"]
    df["log_ctr"] = np.log(df["CTR"])
    # Empirical logit of CR: handles the 47 zero-conversion ads and shrinks
    # rates computed on very few clicks.
    df["elogit_cr"] = np.log((df["Conversions"] + 0.5) / (df["Clicks"] - df["Conversions"] + 0.5))
    df["low_clicks"] = (df["Clicks"] < 30).astype(int)

    # --- Timing -------------------------------------------------------------
    df["log_duration"] = np.log(df["Video_Duration_s"])
    df["strategy"] = pd.Categorical(df.apply(_strategy, axis=1), STRATEGY_ORDER)
    df["value_late"] = (df["Value_Timing_Rel"] > LATE_REVEAL_CUTOFF).astype(float)
    df.loc[df["Value_Timing_Rel"].isna(), "value_late"] = np.nan
    df["value_before_cta"] = (df["Value_CTA_Sequence"] == "VALUE_BEFORE_CTA").astype(int)
    df["duration_tercile"] = pd.qcut(df["Video_Duration_s"], 3, labels=["Short", "Medium", "Long"])

    # --- Creative moderators --------------------------------------------------
    df["hook_group"] = pd.Categorical(
        df["Hook_Type"].map(HOOK_GROUPS),
        ["Question", "Problem", "Narrative", "Curiosity", "Direct"],
    )
    # "Build-up" creative: ads designed to delay the payoff (story, problem
    # set-up, or strong emotional/curiosity opening).
    df["buildup_creative"] = (
        (df["Storytelling"] == 1)
        | (df["hook_group"].isin(["Narrative", "Curiosity"]))
        | (df["Emotion_Intensity"] >= 3)
    ).astype(int)
    df["high_emotion"] = (df["Emotion_Intensity"] >= 3).astype(int)
    df["style_group"] = pd.Categorical(
        df["Video_Style"].where(df["Video_Style"].isin(["UGC_NATIVE", "MIXED"]), "OTHER"),
        ["UGC_NATIVE", "MIXED", "OTHER"],
    )
    df["value_type_group"] = pd.Categorical(
        df["Main_Value_Type"].where(
            df["Main_Value_Type"].isin(["SOCIAL_CONNECTION", "CONVENIENCE_EFFICIENCY", "ENTERTAINMENT"]),
            "OTHER",
        ),
        ["SOCIAL_CONNECTION", "CONVENIENCE_EFFICIENCY", "ENTERTAINMENT", "OTHER"],
    )
    return df


def validate(df: pd.DataFrame) -> None:
    assert len(df) == 223, f"expected 223 ads, got {len(df)}"
    assert df["Brand_ID"].nunique() == 9
    cr = df["Conversions"] / df["Clicks"]
    assert (cr - df["Conversion_Rate"]).abs().max() < 1e-4, "CR != Conversions/Clicks"
    assert np.isfinite(df["impressions"]).all() and (df["impressions"] > 0).all()
    assert df["strategy"].notna().all()


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = clean(load_raw(path))
    validate(df)
    return df


if __name__ == "__main__":
    d = load_data()
    print(d.shape)
    print(d["strategy"].value_counts().sort_index())
    print(pd.crosstab(d["Brand_ID"], d["strategy"]))
