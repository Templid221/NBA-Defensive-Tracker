"""
Step 1 — Understand the 2022-23 matchup data.

Same analysis as 01_explore_matchups.ipynb, runnable without Jupyter:

    python3 explore_matchups.py

Does not produce a final defensive ranking.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SEASON = "2022-23"
DATA_DIR = Path(__file__).resolve().parent
MIN_POSS = 20  # locked working cutoff (see PROJECT_NOTES.md)

pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 120)
pd.set_option("display.max_rows", 40)


def parse_matchup_min(value):
    if pd.isna(value):
        return pd.NA
    text = str(value)
    if ":" not in text:
        return pd.to_numeric(text, errors="coerce")
    minutes, seconds = text.split(":", 1)
    return int(minutes) + int(seconds) / 60


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main():
    matchups = pd.read_csv(DATA_DIR / f"matchups_{SEASON}.csv")
    box = pd.read_csv(DATA_DIR / f"boxstats_{SEASON}.csv")

    trad_path = DATA_DIR / f"tradstats_{SEASON}.csv"
    if trad_path.exists():
        trad = pd.read_csv(trad_path)
        print(f"Loaded traditional stats: {trad.shape}")
    else:
        trad = None
        print("tradstats file not found. Run python3 nba_data_test.py first.")

    print(f"Matchups: {matchups.shape[0]:,} rows, {matchups.shape[1]} columns")
    print(f"Advanced box stats: {box.shape[0]:,} rows, {box.shape[1]} columns")

    section("Matchup dtypes and head")
    print(matchups.dtypes.to_string())
    print("\n", matchups.head().to_string())

    section("Missing values and uniqueness")
    missing = matchups.isna().sum()
    print(missing[missing > 0] if (missing > 0).any() else "None")
    dup_keys = ["OFF_PLAYER_ID", "DEF_PLAYER_ID"]
    print(f"\nDuplicate (off, def) pairs: {matchups.duplicated(dup_keys).sum():,}")
    print(f"Unique offensive players: {matchups['OFF_PLAYER_ID'].nunique():,}")
    print(f"Unique defenders: {matchups['DEF_PLAYER_ID'].nunique():,}")
    print(f"Unique matchup pairs: {matchups[dup_keys].drop_duplicates().shape[0]:,}")

    section("Sample size: possessions and minutes")
    matchups = matchups.copy()
    matchups["MATCHUP_MIN_FLOAT"] = matchups["MATCHUP_MIN"].map(parse_matchup_min)
    print(matchups[["PARTIAL_POSS", "MATCHUP_TIME_SEC", "MATCHUP_MIN_FLOAT", "GP"]].describe().T)
    print("\nPARTIAL_POSS percentiles:")
    print(matchups["PARTIAL_POSS"].quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(
        matchups["PARTIAL_POSS"].clip(upper=matchups["PARTIAL_POSS"].quantile(0.99)),
        bins=40,
    )
    axes[0].set_title("Matchup possessions (clipped at 99th pct)")
    axes[0].set_xlabel("PARTIAL_POSS")
    axes[0].set_ylabel("Rows")
    axes[1].hist(
        matchups["MATCHUP_MIN_FLOAT"].clip(
            upper=matchups["MATCHUP_MIN_FLOAT"].quantile(0.99)
        ),
        bins=40,
    )
    axes[1].set_title("Matchup minutes (clipped at 99th pct)")
    axes[1].set_xlabel("Minutes")
    fig.tight_layout()
    plot_path = DATA_DIR / "explore_sample_size.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"\nSaved plot: {plot_path.name}")

    section("Rows remaining at possession cutoffs")
    rows = []
    for min_poss in [5, 10, 20, 40, 75, 100]:
        kept = matchups[matchups["PARTIAL_POSS"] >= min_poss]
        rows.append(
            {
                "min_possessions": min_poss,
                "matchup_rows": len(kept),
                "pct_of_rows": round(100 * len(kept) / len(matchups), 1),
                "unique_defenders": kept["DEF_PLAYER_ID"].nunique(),
                "unique_off_players": kept["OFF_PLAYER_ID"].nunique(),
                "total_possessions": round(kept["PARTIAL_POSS"].sum(), 1),
            }
        )
    cutoff_table = pd.DataFrame(rows)
    print(cutoff_table.to_string(index=False))
    print(
        f"\nLocked cutoff: PARTIAL_POSS >= {MIN_POSS}."
    )

    section("Raw matchup rates")
    rates = matchups.copy()
    rates["PTS_PER_POSS"] = rates["PLAYER_PTS"] / rates["PARTIAL_POSS"]
    rates["TEAM_PTS_PER_POSS"] = rates["TEAM_PTS"] / rates["PARTIAL_POSS"]
    rates["TOV_PER_POSS"] = rates["MATCHUP_TOV"] / rates["PARTIAL_POSS"]
    rates["FTA_PER_POSS"] = rates["MATCHUP_FTA"] / rates["PARTIAL_POSS"]
    rate_cols = ["PTS_PER_POSS", "MATCHUP_FG_PCT", "MATCHUP_FG3_PCT", "TOV_PER_POSS"]
    print("All rows:")
    print(rates[rate_cols].describe().T)
    stable = rates[rates["PARTIAL_POSS"] >= MIN_POSS]
    print(f"\nRows with PARTIAL_POSS >= {MIN_POSS}: {len(stable):,}")
    print(stable[rate_cols].describe().T)

    if trad is None:
        print("\nSkip baselines: traditional stats not loaded.")
        return

    section("Offensive baselines")
    off = trad.merge(
        box[["PLAYER_ID", "POSS", "TS_PCT", "USG_PCT", "OFF_RATING", "DEF_RATING"]],
        on="PLAYER_ID",
        how="left",
    )
    off["SEASON_PTS_PER_POSS"] = off["PTS"] / off["POSS"]
    off["SEASON_TOV_PER_POSS"] = off["TOV"] / off["POSS"]
    print("Players missing POSS after merge:", off["POSS"].isna().sum())
    print(
        off[
            [
                "PLAYER_NAME",
                "PTS",
                "POSS",
                "SEASON_PTS_PER_POSS",
                "FG_PCT",
                "FG3_PCT",
                "SEASON_TOV_PER_POSS",
            ]
        ].describe()
    )
    print("\nTop scorers (season totals):")
    print(
        off.sort_values("PTS", ascending=False)[
            ["PLAYER_NAME", "PTS", "POSS", "SEASON_PTS_PER_POSS", "FG_PCT", "FG3_PCT"]
        ]
        .head(10)
        .to_string(index=False)
    )

    section(f"Pair-level delta PTS/poss (PARTIAL_POSS >= {MIN_POSS}, not a ranking)")
    pair = rates.merge(
        off[
            [
                "PLAYER_ID",
                "SEASON_PTS_PER_POSS",
                "FG_PCT",
                "FG3_PCT",
                "SEASON_TOV_PER_POSS",
            ]
        ].rename(
            columns={
                "PLAYER_ID": "OFF_PLAYER_ID",
                "FG_PCT": "SEASON_FG_PCT",
                "FG3_PCT": "SEASON_FG3_PCT",
            }
        ),
        on="OFF_PLAYER_ID",
        how="left",
    )
    pair["DELTA_PTS_PER_POSS"] = pair["PTS_PER_POSS"] - pair["SEASON_PTS_PER_POSS"]
    pair["DELTA_FG_PCT"] = pair["MATCHUP_FG_PCT"] - pair["SEASON_FG_PCT"]
    pair["DELTA_TOV_PER_POSS"] = pair["TOV_PER_POSS"] - pair["SEASON_TOV_PER_POSS"]

    sample = pair[pair["PARTIAL_POSS"] >= MIN_POSS].copy()
    print(f"Pairs: {len(sample):,}")
    print("Missing season PTS/poss:", sample["SEASON_PTS_PER_POSS"].isna().sum())
    print(sample[["DELTA_PTS_PER_POSS", "DELTA_FG_PCT", "DELTA_TOV_PER_POSS"]].describe().T)
    print("\nLargest scoring suppression examples (negative delta):")
    cols = [
        "OFF_PLAYER_NAME",
        "DEF_PLAYER_NAME",
        "PARTIAL_POSS",
        "PTS_PER_POSS",
        "SEASON_PTS_PER_POSS",
        "DELTA_PTS_PER_POSS",
    ]
    print(sample.nsmallest(10, "DELTA_PTS_PER_POSS")[cols].to_string(index=False))
    print(
        "\nNext: lock MIN_POSS, then average DELTA_PTS_PER_POSS by defender, "
        "weighted by PARTIAL_POSS."
    )


if __name__ == "__main__":
    main()
