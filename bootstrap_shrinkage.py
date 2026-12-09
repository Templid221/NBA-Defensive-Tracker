import os
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

YOY = "yoy_scores_all_seasons.csv"
MIN_POSS = 1000
REPS = 1000
FOCUS = "2022-23"
rng = np.random.default_rng(42)

SPOT = ["Brook Lopez", "Jaren Jackson Jr.", "Evan Mobley", "Rudy Gobert",
        "Bam Adebayo", "Jrue Holiday", "Herbert Jones", "Alex Caruso",
        "Derrick White", "Mikal Bridges", "Marcus Smart", "Eric Gordon"]

if not os.path.exists(YOY):
    raise SystemExit(f"Could not find {YOY}. Run year_over_year.py first.")
scores = pd.read_csv(YOY)
seasons = sorted(scores["season"].unique())


# ---- Excess points for every matchup row (same method as before) --------------------
def row_excess(season):
    m = pd.read_csv(f"matchups_{season}.csv",
                    usecols=["OFF_PLAYER_ID", "DEF_PLAYER_ID", "PLAYER_PTS", "PARTIAL_POSS"])
    tot = (m.groupby("OFF_PLAYER_ID")[["PLAYER_PTS", "PARTIAL_POSS"]].sum()
             .rename(columns={"PLAYER_PTS": "T_PTS", "PARTIAL_POSS": "T_POSS"}))
    m = m.merge(tot, on="OFF_PLAYER_ID")
    m["DEN"] = m["T_POSS"] - m["PARTIAL_POSS"]
    m = m[m["DEN"] > 0].copy()
    m["BASE_PPP"] = (m["T_PTS"] - m["PLAYER_PTS"]) / m["DEN"]
    m["EXCESS"] = m["PLAYER_PTS"] - m["BASE_PPP"] * m["PARTIAL_POSS"]
    return m[["DEF_PLAYER_ID", "EXCESS", "PARTIAL_POSS"]]


# ---- Bootstrap standard error of each defender's score -----------------------------
def bootstrap_se(m, ids):
    """Resample each defender's matchup rows (his opponents) with replacement and
    recompute his score per 100 possessions. The spread of those scores is the SE."""
    ex = {k: v.values for k, v in m.groupby("DEF_PLAYER_ID")["EXCESS"]}
    po = {k: v.values for k, v in m.groupby("DEF_PLAYER_ID")["PARTIAL_POSS"]}
    out = {}
    for j in ids:
        e, p = ex[j], po[j]
        n = len(e)
        idx = rng.integers(0, n, size=(REPS, n))
        s = 100 * e[idx].sum(axis=1) / p[idx].sum(axis=1)
        out[j] = s.std(ddof=1)
    return out


frames, summary = {}, []
for s in seasons:
    d = scores[(scores["season"] == s) & scores["role_adj"].notna()].copy()
    print(f"{s}: bootstrapping {len(d)} defenders ({REPS} resamples each)...")
    m = row_excess(s)
    se = bootstrap_se(m, d["DEF_PLAYER_ID"].tolist())
    d["se"] = d["DEF_PLAYER_ID"].map(se)

    # Empirical Bayes shrinkage toward the average defender
    mu = d["role_adj"].mean()
    var_obs = d["role_adj"].var()
    noise = (d["se"] ** 2).mean()
    var_true = max(var_obs - noise, 0.0)
    reliability = var_true / var_obs
    d["B"] = var_true / (var_true + d["se"] ** 2)           # 1 = keep score, 0 = ignore it
    d["shrunk"] = mu + d["B"] * (d["role_adj"] - mu)
    post_sd = np.sqrt(d["B"]) * d["se"]
    d["lo"] = d["shrunk"] - 1.96 * post_sd
    d["hi"] = d["shrunk"] + 1.96 * post_sd
    d["rank_shrunk"] = d["shrunk"].rank(method="min").astype(int)
    d["season"] = s

    raw_sig = ((d["role_adj"] - 1.96 * d["se"] > 0) | (d["role_adj"] + 1.96 * d["se"] < 0)).mean()
    shr_sig = ((d["lo"] > 0) | (d["hi"] < 0)).mean()
    summary.append({
        "season": s, "n": len(d),
        "SD of scores": np.sqrt(var_obs),
        "typical SE": np.sqrt(noise),
        "SD of 'true' scores": np.sqrt(var_true),
        "reliability": reliability,
        "% clearly nonzero (unshrunk)": 100 * raw_sig,
        "% clearly nonzero (shrunk)": 100 * shr_sig,
    })
    frames[s] = d

print("\nHow much of the spread in role-adjusted scores is real vs. sampling noise:")
print(pd.DataFrame(summary).round(2).to_string(index=False))
print("\n  reliability = share of the variance in scores that is not sampling noise.")
print("  'true' here means persistent within the season (skill, role, or assignment effects).")

# ---- Compare reliability with the observed year-over-year correlation ---------------
rows = []
rel = {r["season"]: r["reliability"] for r in summary}
for a, b in zip(seasons, seasons[1:]):
    j = frames[a].merge(frames[b], on="DEF_PLAYER_ID", suffixes=("_a", "_b"))
    obs = j["role_adj_a"].corr(j["role_adj_b"])
    ceiling = np.sqrt(rel[a] * rel[b])
    rows.append({"seasons": f"{a} -> {b}", "n": len(j),
                 "observed correlation": obs,
                 "ceiling from sampling noise": ceiling})
print("\nYear-over-year correlation vs. the most noise alone would allow:")
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("  If observed is well below the ceiling, defenders' true scores changed between seasons.")

# ---- Spot check and extremes in the focus season ---------------------------------------
f = frames[FOCUS].sort_values("shrunk")
cols = ["DEF_PLAYER_NAME", "poss", "role_adj", "se", "shrunk", "lo", "hi", "rank_shrunk"]
spot = f[f["DEF_PLAYER_NAME"].isin(SPOT)]
print(f"\nSpot check, {FOCUS} (rank out of {len(f)} by shrunk score; 1 = most suppression):")
print(spot[cols].round(2).to_string(index=False))

print(f"\nBest 10 by shrunk score, {FOCUS}:")
print(f[cols].head(10).round(2).to_string(index=False))
print(f"\nWorst 10 by shrunk score, {FOCUS}:")
print(f[cols].tail(10).round(2).to_string(index=False))

out = pd.concat(frames.values(), ignore_index=True)
out.to_csv("shrinkage_scores_all_seasons.csv", index=False)
print("\nSaved shrinkage_scores_all_seasons.csv")