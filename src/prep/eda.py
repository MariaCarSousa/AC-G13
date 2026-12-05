from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import common_data_funcs as cd
from utils import common_plot_funcs as cp
from utils.separators import title

OUT = cd.out_dir("data_exploration")
sns.set_theme(style = "whitegrid")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
CHANGE_PALETTE = {0: "#4C72B0", 1: "#C44E52"}

def sql(query):
    return cd.run_sql_query(query, db = cd.DB_TRAINING)

df = pd.read_csv(cd.PREPARED / "team_seasons_raw.csv")
df = df[df["points_%"].notna()].copy()  # Only seasons with results
df["decade"] = df["year"] // 10 * 10
df["era"] = pd.cut(df["year"], [1900, 1942, 1967, 1979, 1994, 2009], labels = ["1917-42", "1943-67 (original six)", "1968-79 (expansion)", "1980-94", "1995-2009"])
df["coach_changed_in_season"] = df["coach_changed_in_season"].astype("Int64")
# The (recent) seasons we predict (1995-2003 development, 2005-2009 test)
recent = df[(df["league"] == "NHL") & (df["year"] >= 1995)].copy()

def save(name):
    cp.save_fig(OUT / f"{name}.png")

def save_tight(name):
    plt.savefig(OUT / f"{name}.png", dpi = 120, bbox_inches = "tight")
    plt.close()
    print(f"  saved {cd.rel(OUT / f'{name}.png')}")


title("1. Meet the data")
rows = sql("SELECT (SELECT COUNT(*) FROM Teams) AS teams, (SELECT COUNT(*) FROM Master WHERE playerID IS NOT NULL) AS players, (SELECT COUNT(*) FROM Scoring) AS scoring").iloc[0]
print(pd.DataFrame([("Teams", "one team in one season", rows["teams"]), ("Master", "one person (player or coach)", rows["players"]), ("Scoring", "one player in one team in one season (stint)", rows["scoring"]), ("team_seasons.csv", "one team in one season, with targets and features", len(df))], columns = ["table", "one row is...", "rows"]).to_string(index = False))
years = df["year"]
print("\nSeasons:", years.min(), "to", years.max(), "| missing seasons after 1917:", sorted(set(range(1917, 2010)) - set(years)))

# FIG 01: team-seasons per league and decade
counts = df.groupby(["decade", "league"]).size().unstack(fill_value = 0)
plt.figure(figsize = (8, 5))
sns.heatmap(counts, annot = True, fmt = "d", cmap = "Blues", cbar = False)
plt.title("Team-seasons per league and decade")
save("01_teams_per_league_decade")
print("-> The NHL is almost all the data; other leagues (WHA, PCHA, etc.) are short and old.")

print("\nSummary of the targets (all seasons):")
print(df[["points_%", "penalty_minutes_per_game", "coach_changed_in_season"]].astype(float).describe().round(3))


title("2. One variable: what do the targets look like?")

# FIG 02: the three targets in the recent seasons
fig, axes = plt.subplots(1, 3, figsize = (16, 4))
sns.histplot(recent["points_%"], bins = 25, ax = axes[0])
axes[0].axvline(0.5, color = "k", ls = "--")
axes[0].set_title("points % (1995-2009)")
sns.histplot(recent["penalty_minutes"], bins = 25, ax = axes[1], color = "#55A868")
axes[1].set_title("penalty minutes per season (1995-2009)")
changes = recent["coach_changed_in_season"].dropna().astype(int).value_counts().sort_index()
axes[2].bar(["no change", "changed coach"], changes.values, color = [CHANGE_PALETTE[0], CHANGE_PALETTE[1]])
for i, v in enumerate(changes.values):
    axes[2].annotate(f"{v} ({v / changes.sum():.0%})", (i, v), ha = "center", va = "bottom")
axes[2].set_title("coach changed during the season (1995-2009)")
save("02_targets")
print(f"points %: mean {recent['points_%'].mean():.3f}, median {recent['points_%'].median():.3f}" " -> above .500 because since 1999 a team losing in overtime (or shootout) also gets 1 point")
print(f"coach changes: {changes[1]} of {changes.sum()} ({changes[1] / changes.sum():.1%})," f" imbalance ratio {changes[0] / changes[1]:.1f} to 1 -> (b) is evaluated with F1/AUC, not accuracy")
print(f"always predicting 'no change' would have accuracy {changes[0] / changes.sum():.1%} and find no change at all")

# FIG 03: penalty minutes per game in three views of the same column (all seasons; all seasons with log-scaled counts; 1995-2009 only)
pim = df["penalty_minutes_per_game"].dropna()
fig, axes = plt.subplots(1, 3, figsize = (16, 4))
axes[0].hist(pim, bins = 50)
axes[0].set(title = "all seasons", xlabel = "penalty minutes per game")
axes[1].hist(pim, bins = 50, log = True)
axes[1].set(title = "all seasons, log-scaled counts", xlabel = "penalty minutes per game")
axes[2].hist(recent["penalty_minutes_per_game"], bins = 30, color = "#55A868")
axes[2].axvline(recent["penalty_minutes_per_game"].median(), color = "k", ls = "--", label = "median")
axes[2].axvline(recent["penalty_minutes_per_game"].mean(), color = "#C44E52", ls = "--", label = "mean")
axes[2].set(title = "1995-2009 only", xlabel = "penalty minutes per game")
axes[2].legend()
save("03_penalty_minutes_three_views")
print(f"-> Right-skewed with a long tail of high values (mostly the 1980s); std all seasons" f" {pim.std():.1f}, 1995-2009 only {recent['penalty_minutes_per_game'].std():.1f}: inside one era it is narrower, so (c) trains on recent seasons.")


title("3. Two variables: how does each target change with the features?")

# FIG 04: points % this season vs last season
fig, axes = plt.subplots(1, 2, figsize = (14, 5))
axes[0].scatter(recent["last_season_points_%"], recent["points_%"], s = 10, alpha = 0.4)
axes[0].plot([0.2, 0.8], [0.2, 0.8], "k--", lw = 1, label = "same as last season")
axes[0].set(xlabel = "points % last season", ylabel = "points % this season", title = "this season vs last season (1995-2009)")
axes[0].legend()
nhl_all = df[(df["league"] == "NHL")]
hb = axes[1].hexbin(nhl_all["last_season_points_%"], nhl_all["points_%"], gridsize = 30, mincnt = 1, cmap = "Blues")
plt.colorbar(hb, ax = axes[1], label = "team-seasons")
axes[1].set(xlabel = "points % last season", ylabel = "points % this season", title = "all NHL seasons (hexbin)")
save("04_points_last_vs_this")
r = recent[["last_season_points_%", "points_%"]].corr().iloc[0, 1]
slope = np.polyfit(recent["last_season_points_%"].dropna(), recent.loc[recent["last_season_points_%"].notna(), "points_%"], 1)[0]
print(f"(a) correlation last vs this season: {r:.2f}, slope {slope:.2f}")
print("-> Strong link (the baseline is good), but the slope is below 1: good teams get a bit worse and")
print("   bad teams a bit better (regression to the mean). For (a), Ridge can learn that but the baseline cannot.")

# FIG 05: points % by category; checks whether a new coach, playoffs or 20-goal scorers change the coming season
fig, axes = plt.subplots(1, 3, figsize = (16, 4.5))
sns.boxplot(data = recent, x = "last_season_made_playoffs", y = "points_%", ax = axes[0])
axes[0].set(xlabel = "made the playoffs last season (0/1)")
sns.boxplot(data = recent, x = "coach_new_this_season", y = "points_%", ax = axes[1])
axes[1].set(xlabel = "new coach before the season (0/1)")
sns.boxplot(data = recent, x = "players_with_20_goals", y = "points_%", ax = axes[2])
axes[2].set(xlabel = "players who scored 20+ goals last season")
fig.suptitle("points % by category (1995-2009)")
save("05_points_by_category")
new = recent.groupby("coach_new_this_season")[["last_season_points_%", "points_%"]].median().round(3)
new.columns = ["median points % last season", "median points % this season"]
print(new.to_string())
print("-> Teams that start with a new coach were worse last season, but this season they are about")
print("   as good as the others, so for (a) a new coach alone says little about the coming season.")

# FIG 06: coach change rate per feature, with 95% confidence intervals
b = recent.copy()
b["changed"] = b["coach_changed_in_season"].astype(float)
b["points_%_last_season_5_groups"] = pd.qcut(b["last_season_points_%"], 5, labels = ["worst", "2", "3", "4", "best"])
b["coach_seasons_with_team_groups"] = pd.cut(b["coach_seasons_with_team"], [-1, 0, 1, 3, 100], labels = ["0", "1", "2-3", "4+"])
fig, axes = plt.subplots(1, 4, figsize = (19, 4.5))
for ax, (x, label) in zip(axes, [("points_%_last_season_5_groups", "points % last season (5 groups)"), ("last_season_made_playoffs", "made playoffs last season"), ("coach_new_this_season", "new coach before the season"), ("coach_seasons_with_team_groups", "coach's seasons with the team")]):
    sns.barplot(data = b, x = x, y = "changed", ax = ax, color = "#C44E52", errorbar = ("ci", 95), seed = 0)
    ax.axhline(b["changed"].mean(), color = "k", ls = "--", lw = 1)
    ax.set(xlabel = label, ylabel = "share of teams changing coach")
fig.suptitle("coach change rate by feature, with 95% confidence intervals (dashed = overall rate)")
save("06_coach_change_rate_by_feature")
rate = b.groupby("points_%_last_season_5_groups", observed = True)["changed"].mean()
print("\n(b) share of teams changing coach, by points % last season (5 groups):")
print(rate.round(3).to_string())
print("-> Weaker teams change coach a bit more often, but the confidence intervals overlap: no single")
print("   feature separates the classes well, so (b) is a hard prediction problem.")

# FIG 07: two features at once as a heatmap (interaction between two features)
pivot = b.pivot_table(index = "points_%_last_season_5_groups", columns = "coach_new_this_season", values = "changed", aggfunc = "mean", observed = True)
cnt = b.pivot_table(index = "points_%_last_season_5_groups", columns = "coach_new_this_season", values = "changed", aggfunc = "count", observed = True)
plt.figure(figsize = (6, 5))
sns.heatmap(pivot, annot = pivot.map(lambda v: f"{v:.0%}") + "\n(n=" + cnt.astype(str) + ")", fmt = "", cmap = "Reds", cbar_kws = {"label": "share changing coach"})
plt.xlabel("new coach before the season (0/1)")
plt.ylabel("points % last season (5 groups)")
plt.title("coach change rate by two features")
save("07_coach_change_heatmap")
print("\n(b) coach change rate by points % last season (rows) and new coach before the season (columns):")
print(pivot.round(2).to_string())
print("-> For (b), together the two features say more than each alone: a weak team that kept its coach changes")
print("   them much more often than a weak team that just hired one (the new coach gets time).")


title("4. Time: how does the league change?")
# FIG 08: league averages per season (small multiples)
yearly = sql("""SELECT lgID, year, AVG(GF * 1.0 / G) AS goals_per_game, AVG(PIM * 1.0 / G) AS penalty_minutes_per_game, AVG(PPG * 1.0 / PPC) AS "power_play_%" FROM Teams WHERE lgID IN ('NHL', 'WHA') AND G IS NOT NULL GROUP BY lgID, year ORDER BY lgID, year""").melt(id_vars = ["lgID", "year"], var_name = "stat")
g = sns.relplot(data = yearly, x = "year", y = "value", hue = "lgID", row = "stat", kind = "line", height = 2.8, aspect = 4, facet_kws = {"sharey": False})
g.set_titles("{row_name}")
g.fig.suptitle("League averages per season (small multiples)", y = 1.01)
save_tight("08_league_over_time")
print("-> After the high-scoring first seasons, goals per game peak again in the early 1980s and fall after; penalty minutes peak in the late 1980s.")
print("   The 'normal' values change with the era, so we compare teams inside their season.")
print("\nSpread (std) of points % per era (NHL):")
spread = df[df["league"] == "NHL"].groupby("era", observed = True)["points_%"].std()
print(spread.round(3).to_string())
print("-> The league became more balanced, given modern seasons have a smaller spread of points %.")


title("5. Many variables")
feats = [c for c in recent.columns if c.startswith(("last_", "players_", "goalies_", "coach_")) and c != "coach_id" and not c.startswith("coach_changed_in_season")]  # features only (the coach-change targets also start with "coach_")
rel = pd.DataFrame({"points %": recent[feats].corrwith(recent["points_%"], method = "spearman"), "coach change": recent[feats].corrwith(recent["coach_changed_in_season"].astype(float), method = "spearman"), "penalty minutes": recent[feats].corrwith(recent["penalty_minutes_per_game"], method = "spearman")})
# FIG 09: Spearman correlation of each feature with each target
plt.figure(figsize = (9, 11))
sns.heatmap(rel, annot = True, fmt = ".2f", cmap = "RdBu_r", center = 0, vmin = -0.8, vmax = 0.8, cbar = False)
plt.title("Spearman correlation of each feature with each target (1995-2009)")
save("09_feature_target_correlation")
for task, c in zip(["(a)", "(b)", "(c)"], rel.columns):
    weak = rel.index[rel[c].abs() < 0.05].tolist()
    print(f"{task} {c}: strongest {rel[c].abs().idxmax()} ({rel[c][rel[c].abs().idxmax()]:.2f});" f" almost unrelated (|rho| < 0.05): {weak}")

# FIG 10: box plots per feature, split by the target; features standardized so they share one axis
NAMES = {"last_season_points_%": "points % last season", "last_season_goals_for_per_game": "goals for per game last season", "last_season_goals_against_per_game": "goals against per game last season", "top3_players_points_per_game": "top-3 players' points per game", "goalies_last_season_save_%": "goalies' save % last season", "coach_win_%": "coach's career win %"}
CHANGE_NAMES = {0: "kept coach", 1: "changed coach"}
CHANGE_COLOURS = {CHANGE_NAMES[k]: v for k, v in CHANGE_PALETTE.items()}
box_cols = list(NAMES)
bx = recent[box_cols + ["coach_changed_in_season"]].dropna()
bx[box_cols] = (bx[box_cols] - bx[box_cols].mean()) / bx[box_cols].std()
bx = bx.rename(columns = NAMES).melt(id_vars = "coach_changed_in_season", var_name = "feature", value_name = "standardized value")
bx["coach"] = bx["coach_changed_in_season"].astype(int).map(CHANGE_NAMES)
plt.figure(figsize = (16, 5.5))
ax = sns.boxplot(data = bx, x = "feature", y = "standardized value", hue = "coach", hue_order = list(CHANGE_NAMES.values()), palette = CHANGE_COLOURS, gap = 0.1)
ax.set_xticks(ax.get_xticks(), [t.get_text().replace(" last season", "\nlast season") for t in ax.get_xticklabels()])
plt.xlabel("")
plt.legend(title = None)
plt.title("Features of teams that changed coach vs kept it, standardized, 1995-2009 (dots: beyond 1.5 IQR)")
save("10_boxplots_coach_change")
gap = bx.groupby(["feature", "coach"])["standardized value"].median().unstack()
diff = gap["changed coach"] - gap["kept coach"]
print(f"-> Teams that changed coach differ most in {diff.abs().idxmax()} (median {diff[diff.abs().idxmax()]:+.2f} std), but the boxes of the two classes overlap for every feature: for (b) no feature alone separates them.")


title("6. PCA of the team features")
FEATURES_A = [c for c in recent.columns if c.startswith(("last_", "players_", "goalies_", "coach_")) and c != "coach_id" and not c.startswith("coach_changed")]
mod = recent[recent["year"].between(2005, 2009)]
Z = make_pipeline(SimpleImputer(strategy = "median"), StandardScaler()).fit_transform(mod[FEATURES_A])
pca = PCA().fit(Z)
scores = pca.transform(Z)
loadings = pd.DataFrame(pca.components_[:3].T, index = FEATURES_A, columns = ["PC1", "PC2", "PC3"])
loadings.round(3).to_csv(OUT / "11_pca_loadings.csv")
explained = pca.explained_variance_ratio_
print(f"PCA of {len(FEATURES_A)} features, NHL 2005-2009: PC1 {explained[0]:.1%}, PC2 {explained[1]:.1%}, PC3 {explained[2]:.1%} of the variance; {np.searchsorted(np.cumsum(explained), 0.8) + 1} components for 80%")
for k in range(3):
    rho = pd.Series(scores[:, k]).corr(mod["points_%"].reset_index(drop = True), method = "spearman")
    top = loadings[f"PC{k + 1}"].abs().sort_values(ascending = False).index[:4]
    print(f"PC{k + 1}: Spearman with points % {rho:+.2f}; main features {list(top)}")
# FIG 11: scree plot and the team-seasons on the first two components
fig, axes = plt.subplots(1, 2, figsize = (16, 6.5), gridspec_kw = {"width_ratios": [1, 2]})
axes[0].bar(range(1, len(explained) + 1), explained, color = "#4C72B0")
axes[0].plot(range(1, len(explained) + 1), np.cumsum(explained), color = "#C44E52", marker = ".", label = "cumulative")
axes[0].set(xlabel = "component", ylabel = "share of variance", title = "scree plot: variance per component")
axes[0].legend()
sc = axes[1].scatter(scores[:, 0], scores[:, 1], c = mod["points_%"], cmap = "viridis", s = 25)
plt.colorbar(sc, ax = axes[1], label = "points % (this season)")
axes[1].set(xlabel = f"PC1 ({explained[0]:.0%})", ylabel = f"PC2 ({explained[1]:.0%})", title = "team-seasons 2005-2009 on the first two components, coloured by points %")
save("11_pca")
print("-> One component (team quality last season) carries most of what predicts points %, the other features add small corrections, which is why a shrinkage model (Ridge) should fit task A.")


title("7. Association rules -> coach change")
# Every team-season is a "basket" of conditions; we look for the combinations after which a coach change is most likely
b = recent[recent["coach_changed_in_season"].notna()].copy()
b["change"] = b["coach_changed_in_season"].astype(int)
base_rate = b["change"].mean()
print(f"{len(b)} team-seasons, {b['change'].sum()} changes, base rate {base_rate:.3f}")

def conditions(r):
    # the conditions of one team-season, as items
    items = set()
    pts = r["last_season_points_%"]
    if pd.notna(pts):
        items.add("team: bottom third last season" if pts < 0.47 else "team: top third last season" if pts > 0.56 else "team: middle third last season")
    if pd.notna(r["last_season_points_%_change"]) and r["last_season_points_%_change"] < -0.05:
        items.add("team: got worse last season")
    items.add("coach: new this season" if r["coach_new_this_season"] == 1 else "coach: kept")
    wp = r["coach_win_%"]
    items.add("coach: first job" if pd.isna(wp) else "coach: losing career (<45%)" if wp < 0.45 else "coach: winning career (>55%)" if wp > 0.55 else "coach: average career")
    if r["coach_seasons_with_team"] >= 4:
        items.add("coach: 4+ seasons with the team")
    if r["last_season_coach_changed"] == 1:
        items.add("franchise: changed coach during last season")
    return frozenset(items)


baskets = b.apply(conditions, axis = 1).tolist()
change = b["change"].values
min_support = 0.03
frequent, level = {}, [frozenset([i]) for i in sorted(set().union(*baskets))]
for size in range(1, 4):  # Apriori: a set can only be frequent if all its subsets are
    counts = {c: np.array([c <= bk for bk in baskets]) for c in level}
    kept = {c: m for c, m in counts.items() if m.mean() >= min_support}
    frequent.update(kept)
    items = sorted(set().union(*kept)) if kept else []
    level = list({c | frozenset([i]) for c in kept for i in items if i not in c and all(frozenset(sub) in kept for sub in combinations(c | frozenset([i]), size))})
rules = pd.DataFrame([{"conditions": " + ".join(sorted(c)), "n_conditions": len(c), "support": m.mean(), "teams": int(m.sum()), "confidence": change[m].mean(), "lift": change[m].mean() / base_rate} for c, m in frequent.items()]).sort_values(["lift", "conditions"], ascending = [False, True])  # ties in alphabetical order, so the output is the same in every run
rules.round(4).to_csv(OUT / "12_association_rules.csv", index = False)
print(f"\n{len(rules)} frequent condition sets (support >= {min_support:.0%}). Highest lift (at least 15 team-seasons):")
print(rules[rules["teams"] >= 15].head(8).round(3).to_string(index = False))
print("Lowest lift (safest coaches):")
print(rules[rules["teams"] >= 15].tail(4).round(3).to_string(index = False))
riskiest, safest = rules[rules["teams"] >= 15].iloc[0], rules[rules["teams"] >= 15].tail(4)
print(f"-> For task B, the riskiest combination is '{riskiest['conditions']}' ({riskiest['confidence']:.0%} changes, {riskiest['lift']:.1f} times the base rate),")
print(f"   and {safest['conditions'].str.contains('first job').sum()} of the 4 safest involve a coach in his first job.")
# FIG 12: the rules by support, confidence and lift
plt.figure(figsize = (9, 6))
sc = plt.scatter(rules["support"], rules["confidence"], c = rules["lift"], s = 20 + 15 * rules["n_conditions"] ** 2, cmap = "coolwarm", vmin = 0, vmax = 2.5, edgecolor = "k", lw = 0.3)
plt.colorbar(sc, label = "lift (1 = no effect)")
plt.axhline(base_rate, color = "k", ls = "--", lw = 1, label = f"base rate {base_rate:.0%}")
for i, (_, r) in enumerate(rules[rules["teams"] >= 15].head(3).iterrows()):  # labels staggered so they don't overlap
    plt.annotate(r["conditions"], (r["support"], r["confidence"]), fontsize = 7, xytext = (8, 4 - 11 * i), textcoords = "offset points", arrowprops = {"arrowstyle": "-", "lw": 0.5})
plt.xlabel("support (share of team-seasons)")
plt.ylabel("confidence (change rate)")
plt.title("association rules -> coach change (bigger dot = more conditions)")
plt.legend()
save("12_association_rules")


title("8. Penalty minutes of the players")
# Players (not teams): the shape of their penalty minutes, positions, what is stable from one season to the next, the drift, and which types of players exist
pl = pd.read_csv(cd.PREPARED / "player_seasons.csv")
pl = pl[pl["pim"].notna()]
p05 = pl[pl["year"].between(2005, 2009)]

# FIG 13: penalty minutes of the players in the season, log-scaled counts (skewed, many zeros, a long tail of a few heavily penalized players)
share_100 = (p05["pim"] >= 100).mean()
minutes_100 = p05.loc[p05["pim"] >= 100, "pim"].sum() / p05["pim"].sum()
print(f"2005-2009: {len(p05)} player-seasons, median {p05['pim'].median():.0f} PIM, mean {p05['pim'].mean():.1f}, skewness {p05['pim'].skew():.2f}, zeros {(p05['pim'] == 0).mean():.1%}")
print(f"Players with 100+ PIM: {share_100:.1%} of the players, {minutes_100:.1%} of all penalty minutes")
plt.figure(figsize = (9, 5))
plt.hist(p05["pim"], bins = 60, color = "#4C72B0", log = True)
plt.axvline(p05["pim"].median(), color = "k", ls = "--", label = "median")
plt.axvline(p05["pim"].mean(), color = "#C44E52", ls = "--", label = "mean")
plt.xlabel("penalty minutes in the season")
plt.ylabel("player-seasons (log-scaled counts)")
plt.title("Penalty minutes of the players, 2005-2009")
plt.legend()
save("13_pim_distribution")
print(f"-> For task C, the target is right-skewed: {share_100:.0%} of the players take {minutes_100:.0%} of the minutes, so the largest errors will come from a few heavily penalized players.")

# FIG 14: penalty minutes per game (players with 20+ games) by position
regular = p05[p05["gp"] >= 20].assign(pim_per_game = lambda d: d["pim"] / d["gp"])
by_position = regular.groupby("position")["pim_per_game"].median()
print("\nMedian PIM per game by position (20+ games):", by_position.round(2).to_dict())
plt.figure(figsize = (8, 5))
sns.boxplot(data = regular, x = "position", y = "pim_per_game", order = ["C", "L", "R", "D", "G"], showfliers = False, color = "#4C72B0")
plt.title("PIM per game by position (players with 20+ games, 2005-2009)")
plt.ylabel("penalty minutes per game")
save("14_pim_per_game_by_position")
print(f"-> Defencemen take the most penalty minutes per game ({by_position['D']:.2f}) and goalies almost none ({by_position['G']:.2f}): position is a feature for (c).")

# FIG 15: what is stable from one season to the next, the rate (PIM per game) or the games? Spearman on players who played both seasons; colour = games this season
both = pl[pl["year"].between(2005, 2009) & (pl["last_season_gp"] >= 20) & (pl["gp"] >= 1)].copy()
both["rate"], both["last_rate"] = both["pim"] / both["gp"], both["last_season_pim"] / both["last_season_gp"]
print(f"\nSeason to season (players with 20+ games last season): Spearman of PIM per game {both['rate'].corr(both['last_rate'], method = 'spearman'):.2f}, of games played {both['gp'].corr(both['last_season_gp'], method = 'spearman'):.2f}")
print("-> The rate is a stable trait of the player; games played (injuries, demotions) is what changes. For (c), the past rate is a reliable feature and the games are the hard part.")
plt.figure(figsize = (8, 6.5))
sc = plt.scatter(both["last_season_pim"], both["pim"], c = both["gp"], cmap = "viridis", s = 8, alpha = 0.6)
plt.colorbar(sc, label = "games played this season")
lim = both[["last_season_pim", "pim"]].max().max()
plt.plot([0, lim], [0, lim], "k--", lw = 1)
plt.xlabel("PIM last season")
plt.ylabel("PIM this season")
plt.title("PIM this vs last season: big drops are players who played few games (dark)")
save("15_pim_last_vs_this_by_games")

# Drift: median PIM per game of regular players, by season
trend = pl[pl["gp"] >= 20].assign(rate = lambda d: d["pim"] / d["gp"]).groupby("year")["rate"].median()
print("\nMedian PIM per game (20+ games) by season:", trend.loc[2000:].round(3).to_dict())
print(f"-> After the 2005 rule changes the median rate jumped to {trend[2005]:.2f} and fell every season after, to {trend[2009]:.2f}: the level drifts, so (c) trains on recent seasons.")

# FIG 16: player archetypes, k-means on the playing style of last season (skaters with 20+ games), standardized; k chosen with the silhouette (how well separated) and the elbow (within-groups sum of squares)
style = ["last_season_points_per_game", "last_season_pp_points_per_game", "last_season_sh_points_per_game", "last_season_shots_per_game", "last_season_plus_minus_per_game", "last_3_seasons_pim_per_game", "height", "weight"]
sk = pl[pl["year"].between(2005, 2009) & (pl["position"] != "G") & (pl["last_season_gp"] >= 20)].dropna(subset = style)
Zs = StandardScaler().fit_transform(sk[style])
k_rows = []
for k in range(2, 9):
    km = KMeans(k, n_init = 10, random_state = 0).fit(Zs)
    k_rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Zs, km.labels_, sample_size = 2000, random_state = 0)})
k_table = pd.DataFrame(k_rows).set_index("k")
k_table.round(3).to_csv(OUT / "16_kmeans_choice.csv")
print("\nk-means: choice of k (silhouette: higher = better separated; inertia = within-groups sum of squares: look for the elbow)")
print(k_table.round(3).to_string())
# The silhouette is low for every k and there is no clear elbow, meaning that playing styles are a continuum and dont form well-separated groups. k = 4 is used for interpretation (roles hockey people recognize); the clusters describe the players and are not set features
K = 4
km = KMeans(K, n_init = 10, random_state = 0).fit(Zs)
sk = sk.assign(archetype = km.labels_)
profile = sk.groupby("archetype")[style + ["pim"]].mean()
profile["players"] = sk.groupby("archetype").size()
profile["share_defencemen"] = sk.groupby("archetype")["position"].apply(lambda s: (s == "D").mean())
profile.round(2).to_csv(OUT / "16_archetype_profiles.csv")
print("Profiles (means; pim = penalty minutes in the season predicted):")
print(profile.round(2).to_string())
top_type = profile["pim"].idxmax()
others = profile.drop(index = top_type)
print(f"-> For (c), the most penalized archetype ({top_type}: {profile.loc[top_type, 'pim']:.0f} PIM vs {others['pim'].min():.0f}-{others['pim'].max():.0f} for the others) mixes positions ({profile.loc[top_type, 'share_defencemen']:.0%} defencemen)")
print(f"   and stands out by its past PIM rate ({profile.loc[top_type, 'last_3_seasons_pim_per_game']:.2f} per game vs at most {others['last_3_seasons_pim_per_game'].max():.2f}) and size: position alone does not find these players,")
print("   so (c) also needs the past PIM rate, height and weight as features.")
pca2 = PCA(2).fit(Zs)
xy = pca2.transform(Zs)
fig, axes = plt.subplots(1, 3, figsize = (20, 5.5), gridspec_kw = {"width_ratios": [1, 1, 2]})
axes[0].plot(k_table.index, k_table["silhouette"], marker = "o")
axes[0].set(xlabel = "k (number of archetypes)", ylabel = "silhouette", title = "silhouette (higher = better separated)")
axes[1].plot(k_table.index, k_table["inertia"], marker = "s", color = "#C44E52")
axes[1].set(xlabel = "k (number of archetypes)", ylabel = "within-groups sum of squares", title = "elbow curve (k = 4 used, for interpretation)")
for a in range(K):
    m = sk["archetype"].values == a
    axes[2].scatter(xy[m, 0], xy[m, 1], s = 6, alpha = 0.4, label = f"archetype {a}: {profile.loc[a, 'pim']:.0f} PIM, {profile.loc[a, 'players']} players")
axes[2].set(xlabel = f"PC1 ({pca2.explained_variance_ratio_[0]:.0%})", ylabel = f"PC2 ({pca2.explained_variance_ratio_[1]:.0%})", title = "player archetypes on the first two principal components")
axes[2].legend(fontsize = 8, markerscale = 3)
save("16_player_archetypes")

print(f"\nAll plots saved in {cd.rel(OUT)}/")
