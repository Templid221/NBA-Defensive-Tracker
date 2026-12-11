import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "../figures"
os.makedirs(OUT, exist_ok=True)
FOCUS = "2022-23"
MIN_POSS = 1000
rng = np.random.default_rng(42)

BLUE, ORANGE, GRAY, RED = "#2b6cb0", "#dd6b20", "#718096", "#c53030"
LABEL_NAMES = ["Brook Lopez", "Rudy Gobert", "Evan Mobley", "Jaren Jackson Jr.",
               "Eric Gordon", "Gordon Hayward", "OG Anunoby", "Jrue Holiday",
               "Herbert Jones", "Alex Caruso", "Marcus Smart"]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 200,
})


def have(*files):
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        print(f"  skipped (missing: {', '.join(missing)})")
        return False
    return True


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {OUT}/{name}")


def label_points(ax, df, xcol, ycol):
    for _, r in df[df["DEF_PLAYER_NAME"].isin(LABEL_NAMES)].iterrows():
        ax.scatter(r[xcol], r[ycol], s=36, color=ORANGE, zorder=3)
        ax.annotate(r["DEF_PLAYER_NAME"], (r[xcol], r[ycol]), textcoords="offset points",
                    xytext=(5, 4), fontsize=8)


# ---- Figure 1: the baseline fix ---------------------------------------------------------
print("Figure 1: before and after the baseline fix")
if have("v1_biased_scores_2022-23.csv", "defender_scores_v2_2022-23.csv"):
    old = pd.read_csv("v1_biased_scores_2022-23.csv")
    new = pd.read_csv("defender_scores_v2_2022-23.csv")
    if {"weighted_delta_pts", "total_poss"} <= set(old.columns):
        old = old[old["total_poss"] >= MIN_POSS]
        new = new[new["poss"] >= MIN_POSS]
        v1 = 100 * old["weighted_delta_pts"]
        m1 = np.average(v1, weights=old["total_poss"])
        m2 = np.average(new["score_per100"], weights=new["poss"])
        bins = np.linspace(-20, 20, 41)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
        for ax, vals, mean, title, color in [
            (axes[0], v1, m1, "First version\n(season box-score baseline)", ORANGE),
            (axes[1], new["score_per100"], m2, "Fixed version\n(matchup-based baseline)", BLUE)]:
            ax.hist(np.clip(vals, -20, 20), bins=bins, color=color, alpha=0.8)
            ax.axvline(0, color=GRAY, linestyle="--", linewidth=1)
            ax.axvline(mean, color=RED, linewidth=2)
            ax.set_title(title)
            ax.text(0.97, 0.93, f"average: {mean:+.1f}", transform=ax.transAxes,
                    ha="right", va="top", color=RED, fontsize=10)
            ax.set_xlabel("Score (points per 100 possessions)")
        axes[0].set_ylabel("Number of defenders")
        fig.suptitle("Every point is charged to one defender, so scores should average 0", y=1.02, fontsize=12)
        save(fig, "01_baseline_fix.png")
    else:
        print("  skipped (old scores file has different columns)")

# ---- Figure 2: score vs height of the players guarded --------------------------------------
print("Figure 2: score vs. who a defender guards")
if have("yoy_scores_all_seasons.csv"):
    yoy = pd.read_csv("yoy_scores_all_seasons.csv")
    d = yoy[(yoy["season"] == FOCUS) & yoy["role_adj"].notna()]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.scatter(d["guarded_height"], d["score_per100"], s=14, alpha=0.45, color=BLUE)
    slope, icpt = np.polyfit(d["guarded_height"], d["score_per100"], 1)
    xs = np.linspace(d["guarded_height"].min(), d["guarded_height"].max(), 50)
    ax.plot(xs, icpt + slope * xs, color=GRAY, linewidth=2)
    ax.axhline(0, color=GRAY, linestyle="--", linewidth=1)
    r = d["guarded_height"].corr(d["score_per100"])
    ax.text(0.03, 0.95, f"correlation {r:.2f}\n{slope:.1f} points per 100 for each extra inch",
            transform=ax.transAxes, va="top", fontsize=10)
    label_points(ax, d, "guarded_height", "score_per100")
    ax.set_xlabel("Average height of the players he guards (inches)")
    ax.set_ylabel("Matchup suppression score (points per 100)\nlower = opponents scored less")
    ax.set_title(f"The score mostly reflects who a defender is assigned to guard ({FOCUS})")
    save(fig, "02_score_vs_opponent_height.png")

# ---- Figure 3: how much do the role controls explain? ---------------------------------------
print("Figure 3: variance explained by role controls")
if have("rich_role_scores_all_seasons.csv"):
    rich = pd.read_csv("rich_role_scores_all_seasons.csv")
    rows = []
    for s, g in rich.groupby("season"):
        n = len(g)
        v = g["score_per100"].var(ddof=0)
        ra = 1 - g["adj_A"].var(ddof=0) / v
        rb = 1 - g["adj_B"].var(ddof=0) / v
        rows.append((s, 1 - (1 - ra) * (n - 1) / (n - 2), 1 - (1 - rb) * (n - 1) / (n - 5)))
    t = pd.DataFrame(rows, columns=["season", "A", "B"])
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ba = ax.bar(x - 0.2, t["A"], 0.38, color=BLUE, label="Height of players guarded")
    bb = ax.bar(x + 0.2, t["B"], 0.38, color=ORANGE,
                label="Height, usage, assists, rebounds of players guarded")
    for bars in (ba, bb):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    f"{b.get_height():.2f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(t["season"])
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Share of the variance in scores explained\n(adjusted R squared)")
    ax.set_title("Who a defender guards explains most of his score")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "03_variance_explained.png")

# ---- Figure 4: year-over-year stability -----------------------------------------------------------
print("Figure 4: year-over-year stability")
if have("yoy_scores_all_seasons.csv"):
    seasons = sorted(yoy["season"].unique())
    pairs = list(zip(seasons, seasons[1:]))
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 4.8), squeeze=False)
    for ax, (a, b) in zip(axes[0], pairs):
        j = (yoy[yoy["season"] == a].merge(yoy[yoy["season"] == b], on="DEF_PLAYER_ID",
                                           suffixes=("_a", "_b"))
                 .dropna(subset=["role_adj_a", "role_adj_b"]))
        ax.scatter(j["role_adj_a"], j["role_adj_b"], s=12, alpha=0.45, color=BLUE)
        lim = np.nanmax(np.abs(j[["role_adj_a", "role_adj_b"]].values)) * 1.05
        ax.plot([-lim, lim], [-lim, lim], color=GRAY, linestyle="--", linewidth=1)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        r = j["role_adj_a"].corr(j["role_adj_b"])
        ax.text(0.04, 0.95, f"correlation {r:.2f}\n{len(j)} defenders", transform=ax.transAxes,
                va="top", fontsize=10)
        ax.set_xlabel(f"Role-adjusted score, {a}")
        ax.set_ylabel(f"Role-adjusted score, {b}")
        ax.set_title(f"{a} to {b}")
    fig.suptitle("The scores are stable from one season to the next", y=1.02, fontsize=12)
    save(fig, "04_year_over_year.png")

# ---- Figure 5: noise vs number of possessions ---------------------------------------------------------
print("Figure 5: noise and sample size")
if have("shrinkage_scores_all_seasons.csv"):
    sh = pd.read_csv("shrinkage_scores_all_seasons.csv")
    f = sh[sh["season"] == FOCUS]
    c = np.median(f["se"] * np.sqrt(f["poss"]))
    xs = np.linspace(f["poss"].min(), f["poss"].max(), 200)
    band = 1.96 * c / np.sqrt(xs)
    outside = f["role_adj"].abs() > 1.96 * f["se"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.fill_between(xs, -band, band, color=GRAY, alpha=0.2, label="range expected from luck alone")
    ax.scatter(f.loc[~outside, "poss"], f.loc[~outside, "role_adj"], s=14, alpha=0.55,
               color=GRAY, label="not clearly different from average")
    ax.scatter(f.loc[outside, "poss"], f.loc[outside, "role_adj"], s=14, alpha=0.7,
               color=BLUE, label="clearly different from average")
    ax.axhline(0, color=GRAY, linewidth=1)
    ax.set_xlabel("Matchup possessions defended")
    ax.set_ylabel("Role-adjusted score (points per 100)")
    ax.set_title(f"More possessions, less noise ({FOCUS})")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "05_noise_vs_possessions.png")

# ---- Figure 6: agreement with DEF_RATING ------------------------------------------------------------------
print("Figure 6: agreement with DEF_RATING")
if have("def_rating_comparison_all_seasons.csv"):
    cmp_ = pd.read_csv("def_rating_comparison_all_seasons.csv")
    f = cmp_[cmp_["season"] == FOCUS]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.scatter(f["REL_DEF"], f["role_adj"], s=14, alpha=0.45, color=BLUE)
    ax.axhline(0, color=GRAY, linestyle="--", linewidth=1)
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1)
    r = f["REL_DEF"].corr(f["role_adj"])
    ax.text(0.03, 0.95, f"correlation {r:.2f}\n{len(f)} defenders", transform=ax.transAxes,
            va="top", fontsize=10)
    label_points(ax, f, "REL_DEF", "role_adj")
    ax.set_xlabel("Team-adjusted on-court DEF_RATING (lower = better defense)")
    ax.set_ylabel("Role-adjusted matchup score (lower = more suppression)")
    ax.set_title(f"The matchup score does not agree with DEF_RATING ({FOCUS})")
    save(fig, "06_vs_def_rating.png")

# ---- Figure 7: stayers vs movers ------------------------------------------------------------------------------
print("Figure 7: defenders who changed teams")
if have("team_change_pairs.csv"):
    tc = pd.read_csv("team_change_pairs.csv")
    res = []
    for label, sub in [("Stayed on\nsame team", tc[~tc["moved"]]), ("Changed\nteams", tc[tc["moved"]])]:
        a, b = sub["role_adj_a"].values, sub["role_adj_b"].values
        n = len(a)
        r = np.corrcoef(a, b)[0, 1]
        idx = rng.integers(0, n, size=(2000, n))
        A, B = a[idx] - a[idx].mean(axis=1, keepdims=True), b[idx] - b[idx].mean(axis=1, keepdims=True)
        boots = (A * B).sum(axis=1) / np.sqrt((A ** 2).sum(axis=1) * (B ** 2).sum(axis=1))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        res.append((label, n, r, lo, hi))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for i, (label, n, r, lo, hi) in enumerate(res):
        ax.bar(i, r, 0.55, color=[BLUE, ORANGE][i])
        ax.errorbar(i, r, yerr=[[r - lo], [hi - r]], color="black", capsize=5)
        ax.text(i, 0.04, f"{r:.2f}\nn={n}", ha="center", va="bottom", color="white", fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([x[0] for x in res])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Season-to-season correlation")
    ax.set_title("Scores mostly follow the player, not the team")
    save(fig, "07_team_changes.png")

# ---- Table: spot check ---------------------------------------------------------------------------------------------------
print("Table: spot check")
if have("def_rating_comparison_all_seasons.csv", "shrinkage_scores_all_seasons.csv"):
    f = cmp_[cmp_["season"] == FOCUS].copy()
    f = f.drop(columns=[c for c in f.columns if c.startswith(("shrunk", "lo", "hi"))])
    f["Matchup rank"] = f["role_adj"].rank(method="min").astype(int)
    f["DEF_RATING rank"] = f["REL_DEF"].rank(method="min").astype(int)
    s = sh[sh["season"] == FOCUS][["DEF_PLAYER_ID", "shrunk", "lo", "hi"]]
    t = f.merge(s, on="DEF_PLAYER_ID", how="left")
    t = t[t["DEF_PLAYER_NAME"].isin(LABEL_NAMES)].sort_values("Matchup rank")
    t = t[["DEF_PLAYER_NAME", "Matchup rank", "shrunk", "lo", "hi", "DEF_RATING rank"]]
    t.columns = ["Defender", f"Matchup rank (of {len(f)})", "Shrunk score", "95% low",
                 "95% high", f"DEF_RATING rank (of {len(f)})"]
    t.round(2).to_csv(f"{OUT}/spot_check_table.csv", index=False)
    print(t.round(2).to_string(index=False))
    print(f"  saved {OUT}/spot_check_table.csv")

print(f"\nDone. Open the '{OUT}' folder to see the images.")