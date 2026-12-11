"""
Step 2 — Defender-level matchup suppression (exploratory).

Uses the locked pair cutoff PARTIAL_POSS >= 20.

    python3 defender_scores.py

Negative weighted delta: opponents scored fewer PTS/poss than their season rate.
This is not a final ranking.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SEASON = "2022-23"
DATA_DIR = Path(__file__).resolve().parent
MIN_POSS = 20  # locked pair-level cutoff
MIN_DEF_POSS = 400  # extra filter for printed tables only (noisy if lower)

pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 140)
pd.set_option("display.max_rows", 50)


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def weighted_avg(df, value_col, weight_col):
    w = df[weight_col]
    return (df[value_col] * w).sum() / w.sum()


def main():
    matchups = pd.read_csv(DATA_DIR / f"matchups_{SEASON}.csv")
    box = pd.read_csv(DATA_DIR / f"boxstats_{SEASON}.csv")
    trad = pd.read_csv(DATA_DIR / f"tradstats_{SEASON}.csv")

    off = trad.merge(
        box[["PLAYER_ID", "POSS", "DEF_RATING"]],
        on="PLAYER_ID",
        how="left",
    )
    off["SEASON_PTS_PER_POSS"] = off["PTS"] / off["POSS"]

    pair = matchups.merge(
        off[["PLAYER_ID", "SEASON_PTS_PER_POSS"]].rename(
            columns={"PLAYER_ID": "OFF_PLAYER_ID"}
        ),
        on="OFF_PLAYER_ID",
        how="left",
    )
    pair = pair[pair["PARTIAL_POSS"] >= MIN_POSS].copy()
    pair["PTS_PER_POSS"] = pair["PLAYER_PTS"] / pair["PARTIAL_POSS"]
    pair["DELTA_PTS_PER_POSS"] = pair["PTS_PER_POSS"] - pair["SEASON_PTS_PER_POSS"]

    section("Pair filter")
    print(f"MIN_POSS = {MIN_POSS}")
    print(f"Pairs: {len(pair):,}")
    print(f"Missing season baseline: {pair['SEASON_PTS_PER_POSS'].isna().sum()}")

    def_scores = (
        pair.groupby(["DEF_PLAYER_ID", "DEF_PLAYER_NAME"], as_index=False)
        .apply(
            lambda g: pd.Series(
                {
                    "n_opponents": g["OFF_PLAYER_ID"].nunique(),
                    "total_poss": g["PARTIAL_POSS"].sum(),
                    "weighted_delta_pts": weighted_avg(
                        g, "DELTA_PTS_PER_POSS", "PARTIAL_POSS"
                    ),
                }
            ),
            include_groups=False,
        )
    )

    def_box = box[["PLAYER_ID", "DEF_RATING", "MIN", "GP"]].rename(
        columns={"PLAYER_ID": "DEF_PLAYER_ID", "MIN": "SEASON_MIN", "GP": "SEASON_GP"}
    )
    def_scores = def_scores.merge(def_box, on="DEF_PLAYER_ID", how="left")
    def_scores = def_scores.sort_values("weighted_delta_pts")

    out_csv = DATA_DIR / f"defender_scores_{SEASON}.csv"
    def_scores.to_csv(out_csv, index=False)

    section("Defender-level possession totals")
    print(def_scores["total_poss"].describe().to_string())
    print("\nDefenders remaining at total-possession floors:")
    for floor in [100, 200, 400, 800, 1200]:
        n = (def_scores["total_poss"] >= floor).sum()
        print(f"  total_poss >= {floor:4d}: {n:3d} defenders")

    shown = def_scores[def_scores["total_poss"] >= MIN_DEF_POSS].copy()
    print(f"\nPrinted tables use total_poss >= {MIN_DEF_POSS} ({len(shown)} defenders).")
    print(f"Saved all {len(def_scores)} defenders to {out_csv.name}")

    cols = [
        "DEF_PLAYER_NAME",
        "n_opponents",
        "total_poss",
        "weighted_delta_pts",
        "DEF_RATING",
        "SEASON_MIN",
    ]
    section("Lowest weighted delta (opponents scored less than usual)")
    print(shown.nsmallest(15, "weighted_delta_pts")[cols].to_string(index=False))
    section("Highest weighted delta (opponents scored more than usual)")
    print(shown.nlargest(15, "weighted_delta_pts")[cols].to_string(index=False))

    valid = shown.dropna(subset=["weighted_delta_pts", "DEF_RATING"])
    corr = valid["weighted_delta_pts"].corr(valid["DEF_RATING"])
    section("Check vs NBA DEF_RATING")
    print(f"Pearson correlation (n = {len(valid)}): {corr:.3f}")
    print("Both metrics: lower is better, so a positive correlation is the expected direction.")
    print("A weak correlation is still useful — it means the matchup metric is not just DEF_RATING again.")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(valid["DEF_RATING"], valid["weighted_delta_pts"], alpha=0.45, s=18)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("NBA DEF_RATING (lower = better team defense on-court)")
    ax.set_ylabel("Weighted delta PTS/poss (lower = more suppression)")
    ax.set_title(f"Matchup suppression vs DEF_RATING ({SEASON}, n={len(valid)})")
    fig.tight_layout()
    plot_path = DATA_DIR / "defender_vs_defrating.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"Saved plot: {plot_path.name}")


if __name__ == "__main__":
    main()
