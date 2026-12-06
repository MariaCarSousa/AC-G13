import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest

from utils import common_data_funcs as cd
from utils import common_plot_funcs as cp
from utils.separators import title, section, nl

OUT = cd.out_dir("data_quality")
sns.set_theme(style = "whitegrid")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

conn = sqlite3.connect(cd.DB_TRAINING)
teams = pd.read_sql("SELECT * FROM Teams", conn)
master = pd.read_sql("SELECT * FROM Master", conn)
scoring = pd.read_sql("SELECT * FROM Scoring", conn)
goalies = pd.read_sql("SELECT * FROM Goalies", conn)
coaches = pd.read_sql("SELECT * FROM Coaches", conn)
conn.close()
seasons = pd.read_csv(cd.PREPARED / "team_seasons_raw.csv")
seasons = seasons[seasons["points_%"].notna()]  # Only seasons with results

teams["decade"] = teams["year"] // 10 * 10
teams["pts_pct"] = teams["Pts"] / (2 * teams["G"])
teams["gf_pg"] = teams["GF"] / teams["G"]
teams["ga_pg"] = teams["GA"] / teams["G"]
teams["pim_pg"] = teams["PIM"] / teams["G"]

def save(name):
    cp.save_fig(OUT / f"{name}.png")

title("Data quality evaluation")
section("1. Keys and orphans")
# The 8 tables the project uses: the 5 the test set provides (Teams, Master, Scoring, Goalies, Coaches) and 3 used only for past-season features (playoff wins, players' and coaches' awards).
conn = sqlite3.connect(cd.DB_TRAINING)
teams_post = pd.read_sql("SELECT * FROM TeamsPost", conn)
awards_players = pd.read_sql("SELECT * FROM AwardsPlayers", conn)
awards_coaches = pd.read_sql("SELECT * FROM AwardsCoaches", conn)
USED = {"Teams": teams, "Master": master, "Scoring": scoring, "Goalies": goalies, "Coaches": coaches, "TeamsPost": teams_post, "AwardsPlayers": awards_players, "AwardsCoaches": awards_coaches}
RAW_COLUMNS = {name: list(pd.read_sql(f"SELECT * FROM {name} LIMIT 0", conn).columns) for name in USED}
conn.close()
WINDOW = (1981, 2009)
SCOPES = ["all seasons", f"window {WINDOW[0]}-{WINDOW[1]}"] # We'll test two scopes: all seasons vs the seasons we train on and predict (1981 to 2009: predicting 1995 with the longest window and the inner seasons reaches back to 1981)
recent_people = set(scoring.loc[scoring["year"].between(*WINDOW), "playerID"]) | set(goalies.loc[goalies["year"].between(*WINDOW), "playerID"]) | set(coaches.loc[coaches["year"].between(*WINDOW), "coachID"])

def scoped(name, scope, rows = None):
    rows = USED[name] if rows is None else rows
    if scope == SCOPES[0]:
        return rows
    if "year" in rows:
        return rows[rows["year"].between(*WINDOW)]
    ids = rows["playerID"].isin(recent_people)
    if "coachID" in rows:
        ids |= rows["coachID"].isin(recent_people)
    return rows[ids]

dq = {(scope, name): {} for scope in SCOPES for name in USED}

def sql(query):
    return cd.run_sql_query(query, db = cd.DB_TRAINING)

def quoted(cols):
    return ", ".join(f'"{c}"' for c in cols)

def in_scope(name, scope):
    if scope == SCOPES[0]:
        return "1 = 1"
    if "year" in RAW_COLUMNS[name]:
        return f"year BETWEEN {WINDOW[0]} AND {WINDOW[1]}"
    recent = f"SELECT playerID FROM Scoring WHERE year BETWEEN {WINDOW[0]} AND {WINDOW[1]} UNION SELECT playerID FROM Goalies WHERE year BETWEEN {WINDOW[0]} AND {WINDOW[1]} UNION SELECT coachID FROM Coaches WHERE year BETWEEN {WINDOW[0]} AND {WINDOW[1]}"
    return f"(playerID IN ({recent}) OR coachID IN ({recent}))"

def is_key(table, cols, where = "1 = 1"):
    # A key has no missing values and no value repeated
    nulls = sql(f"SELECT COUNT(*) AS n FROM {table} WHERE ({where}) AND (" + " OR ".join(f'"{c}" IS NULL' for c in cols) + ")")["n"][0]
    repeated = sql(f"SELECT COUNT(*) AS n FROM (SELECT 1 FROM {table} WHERE {where} GROUP BY {quoted(cols)} HAVING COUNT(*) > 1)")["n"][0]
    return bool(nulls == 0 and repeated == 0)

keys = pd.DataFrame([("Teams", "year, tmID", is_key("Teams", ["year", "tmID"])), ("Master", "playerID (players only)", is_key("Master", ["playerID"], "playerID IS NOT NULL")), ("Scoring", "playerID, year, stint", is_key("Scoring", ["playerID", "year", "stint"])), ("Goalies", "playerID, year, stint", is_key("Goalies", ["playerID", "year", "stint"])), ("Coaches", "coachID, year, tmID, stint", is_key("Coaches", ["coachID", "year", "tmID", "stint"])), ("TeamsPost", "year, tmID", is_key("TeamsPost", ["year", "tmID"])), ("AwardsPlayers", "playerID, award, year, lgID", is_key("AwardsPlayers", ["playerID", "award", "year", "lgID"])), ("AwardsCoaches", "coachID, award, year, lgID", is_key("AwardsCoaches", ["coachID", "award", "year", "lgID"]))], columns = ["table", "columns", "is a key"])
print("Keys:")
print(keys.to_string(index = False))
nl()

def orphans(table, cols, other, where = "1 = 1"):
    # Rows of table whose cols match no row of other (LEFT JOIN ... IS NULL)
    on = " AND ".join(f'a."{c}" = b."{c}"' for c in cols)
    return int(sql(f'SELECT COUNT(*) AS n FROM (SELECT * FROM {table} WHERE {where}) a LEFT JOIN (SELECT DISTINCT {quoted(cols)} FROM {other}) b ON {on} WHERE b."{cols[0]}" IS NULL')["n"][0])


orph = pd.DataFrame([("Scoring.playerID -> Master", orphans("Scoring", ["playerID"], "Master"), len(scoring)), ("Scoring.(year, tmID) -> Teams", orphans("Scoring", ["year", "tmID"], "Teams"), len(scoring)), ("Goalies.(year, tmID) -> Teams", orphans("Goalies", ["year", "tmID"], "Teams"), len(goalies)), ("Coaches.(year, tmID) -> Teams", orphans("Coaches", ["year", "tmID"], "Teams"), len(coaches)), ("TeamsPost.(year, tmID) -> Teams", orphans("TeamsPost", ["year", "tmID"], "Teams"), len(teams_post)), ("AwardsPlayers.playerID -> Master", orphans("AwardsPlayers", ["playerID"], "Master"), len(awards_players)), ("AwardsCoaches.coachID -> Coaches", orphans("AwardsCoaches", ["coachID"], "Coaches"), len(awards_coaches))], columns = ["foreign key", "orphan rows", "rows"])
print("Orphans:")
print("\n" + orph.to_string(index = False))
print("  (!) If all counts are 0, our joins in build_analysis_tables.py do not lose rows!")
nl()

# Uniqueness (repeated keys) and consistency (orphan rows) of every used table (by scope)
KEYS = {"Teams": ["year", "tmID"], "Master": ["playerID"], "Scoring": ["playerID", "year", "stint"], "Goalies": ["playerID", "year", "stint"], "Coaches": ["coachID", "year", "tmID", "stint"], "TeamsPost": ["year", "tmID"], "AwardsPlayers": ["playerID", "award", "year", "lgID"], "AwardsCoaches": ["coachID", "award", "year", "lgID"]}
REFERENCES = [("Scoring", ["playerID"], "Master"), ("Scoring", ["year", "tmID"], "Teams"), ("Goalies", ["year", "tmID"], "Teams"), ("Coaches", ["year", "tmID"], "Teams"), ("TeamsPost", ["year", "tmID"], "Teams"), ("AwardsPlayers", ["playerID"], "Master"), ("AwardsCoaches", ["coachID"], "Coaches")]
for scope in SCOPES:
    for name in USED:
        not_null = " AND ".join(f'"{c}" IS NOT NULL' for c in KEYS[name])
        dq[scope, name]["repeated keys"] = int(sql(f"SELECT COALESCE(SUM(n - 1), 0) AS n FROM (SELECT COUNT(*) AS n FROM {name} WHERE {in_scope(name, scope)} AND {not_null} GROUP BY {quoted(KEYS[name])} HAVING COUNT(*) > 1)")["n"][0])
        dq[scope, name]["orphans"] = sum(orphans(table, cols, other, in_scope(name, scope)) for table, cols, other in REFERENCES if table == name)


section("2. Missing values")
fig, axes = plt.subplots(1, 2, figsize = (14, 5))
for ax, (name, df) in zip(axes, [("Teams", teams), ("Master (players and coaches)", master)]):
    miss = (100 * df.isna().mean()).loc[lambda s: s > 0].sort_values()
    miss.plot.barh(ax = ax, color = "#4C72B0")
    ax.set(xlabel = "% missing", title = f"{name}: missing values per column")
# FIG 01: how many values are missing in each column
save("01_missing_per_column")

cols = ["confID", "divID", "PIM", "PPG", "PPC", "PKG", "PKC", "SHF", "BenchMinor", "T", "OTL", "SoW"]
by_decade = sql("SELECT (year / 10) * 10 AS decade, " + ", ".join(f'SUM("{c}" IS NULL) * 1.0 / COUNT(*) AS "{c}"' for c in cols) + " FROM Teams GROUP BY decade ORDER BY decade").set_index("decade")
plt.figure(figsize = (11, 5))
sns.heatmap(by_decade.T, cmap = "Blues", vmin = 0, vmax = 1, annot = True, fmt = ".0%", cbar = False)
plt.title("Teams: share of missing values per decade")
plt.xlabel("decade")
# FIG 02: share of missing data on Teams by decade
save("02_missing_by_decade_teams")
first_full = {c: int(by_decade.index[by_decade[c] == 0].min()) if (by_decade[c] == 0).any() else None for c in ["PIM", "PPG", "BenchMinor", "confID", "divID"]}
print("First decade with no missing values:", first_full)
# INTERPRETATION!!!
print("--> The gaps appear to be structural (either the stat did not exist or was not recorded), not randomly missing data.")
print(f"   Because our intended training seasons ({WINDOW[0]}-{WINDOW[1]}) are complete, these columns are usable for us.")
nl()

# Patterns of "missingness" in Master (players only): columns go missing together
players = master[master["playerID"].notna()].copy()
pattern = players[["height", "weight", "birthYear", "pos"]].isna().value_counts().rename("players").reset_index().replace({True: "missing", False: "."})
print("\nPatterns of missing values (players):")
print(pattern.to_string(index = False))
print("--> Height and weight are almost always missing together, so one cannot be predicted from the other, and the regression needs other columns.")
# Are old players missing more often? (if yes, not missing completely at random)
players["first_season"] = scoring.groupby("playerID")["year"].min().reindex(players["playerID"]).values
players["first_decade"] = players["first_season"] // 10 * 10
why = players.groupby("first_decade")[["height", "weight", "birthYear"]].apply(lambda d: 100 * d.isna().mean())
why.plot(marker = "o", figsize = (9, 4))
plt.ylabel("% missing")
plt.xlabel("decade of the player's first season")
plt.title("Players: missing values by era")
# FIG 03a: missing data in Players by era
save("03a_missing_by_era_players")
# INTERPRETATION!!!
print("--> Missing height/weight depends on the era (old players), so it is not missing completely at random. ")
print("    As such, filling up missing data with the global median would make old players look like modern ones, thus a median per era and position, or a regression on them, is likely better.")
nl()

# How to fill missing height and weight? (stragety: hide values we know, fill them, measure the error)
# Height and weight are often missing together, so predicting one from the other only works for the few players missing just one
# For the others we use what we know (if available): the era (first season) and the position
players["pos_group"] = players["pos"].str[0].map({"D": "defense", "G": "goalie"}).fillna("forward")
players.loc[players["pos"].isna(), "pos_group"] = "unknown"
players["first_decade"] = players["first_decade"].fillna(players["first_decade"].median())


def fill_size(known, missing, col, method):
    if method == "global median":
        return pd.Series(known[col].median(), index = missing.index)
    if method == "median per decade":
        by = known.groupby("first_decade")[col].median()
        return missing["first_decade"].map(by).fillna(known[col].median())
    if method == "median per decade and position":
        by = known.groupby(["first_decade", "pos_group"])[col].median()
        keys = list(zip(missing["first_decade"], missing["pos_group"]))
        return pd.Series([by.get(k, np.nan) for k in keys], index = missing.index).fillna(fill_size(known, missing, col, "median per decade"))
    # + linear regression on the first season and the position
    from sklearn.linear_model import LinearRegression

    x_known = pd.get_dummies(known[["first_season", "pos_group"]], columns = ["pos_group"], dtype = float)
    x_miss = pd.get_dummies(missing[["first_season", "pos_group"]], columns = ["pos_group"], dtype = float).reindex(columns = x_known.columns, fill_value = 0)
    model = LinearRegression().fit(x_known.fillna(x_known.median()), known[col])
    return pd.Series(model.predict(x_miss.fillna(x_known.median())), index = missing.index)

methods = ["global median", "median per decade", "median per decade and position", "linear regression"]
full = players.dropna(subset = ["height", "weight", "first_season"])
rng = np.random.default_rng(0)
errors = []
for rep in range(20):
    # Hide the size of 20% of the players, mostly old ones like the real missing values (important!)
    p_hide = np.where(full["first_season"] < 1980, 0.4, 0.05)
    hide = rng.random(len(full)) < p_hide
    known, missing = full[~hide], full[hide]
    for col in ["height", "weight"]:
        for m in methods:
            err = fill_size(known, missing, col, m) - missing[col]
            errors.append({"column": col, "method": m, "MAE": err.abs().mean()})

imp = pd.DataFrame(errors).groupby(["column", "method"])["MAE"].agg(["mean", "std"]).round(2)
print("\nFilling hidden height (inches) and weight (pounds), 20 repetitions:")
print(imp.to_string())
imp_plot = pd.DataFrame(errors).pivot_table(index = "method", columns = "column", values = "MAE").loc[methods]
imp_plot.plot.barh(subplots = True, layout = (1, 2), figsize = (13, 3.5), legend = False, sharex = False, color = "#4C72B0")
plt.suptitle("Error when filling hidden heights and weights (lower is better)")
# FIG 03a: results of comparing methods for filling height and weight
save("03b_fill_height_weight")
best = {col: imp.loc[col]["mean"].idxmin() for col in ["height", "weight"]}
print(f"Best method: height '{best['height']}', weight '{best['weight']}'; will be used on the later cleaning up stage.")
only_one = (players["height"].isna() != players["weight"].isna()).sum()

# Missing values of the features we built (team_seasons), per season
feat = [c for c in seasons.columns if c.startswith(("last_", "players_", "goalies_", "coach_")) and c != "coach_id" and not c.startswith("coach_changed_in_season")]
by_year = seasons[feat].isna().groupby(seasons["year"]).mean()
plt.figure(figsize = (14, 7))
sns.heatmap(by_year.T, cmap = "Blues", vmin = 0, vmax = 1, cbar_kws = {"label": "share missing"})
plt.title("Share of teams with a missing value, per season")
# FIG 04: missing data in Teams by season
save("04_missing_features_by_season")
recent = by_year.loc[by_year.index >= WINDOW[0]].mean().sort_values(ascending = False)
nl()
print(f"Features with more missing data since {WINDOW[0]} (the seasons we train on):")
print((100 * recent.head(6)).round(1).to_string())
nl()

# Completeness of every used table, = empty cells over all its original columns
for scope in SCOPES:
    for name in USED:
        r = sql(f"SELECT COUNT(*) AS rows, COALESCE(SUM(" + " + ".join(f'("{c}" IS NULL)' for c in RAW_COLUMNS[name]) + f"), 0) AS empty FROM {name} WHERE {in_scope(name, scope)}")
        dq[scope, name].update(rows = int(r["rows"][0]), cells = int(r["rows"][0]) * len(RAW_COLUMNS[name]), empty = int(r["empty"][0]))


section("3. Redundant data")

derived = sql("SELECT AVG(CASE WHEN Pts = 2 * W + COALESCE(T, 0) + COALESCE(OTL, 0) THEN 1.0 ELSE 0 END) AS pts, AVG(CASE WHEN G = W + L + COALESCE(T, 0) + COALESCE(OTL, 0) THEN 1.0 ELSE 0 END) AS games FROM Teams")
print("Pts == 2*W + T + OTL in", derived["pts"].round(3)[0] * 100, "% of rows")
print("G == W + L + T + OTL in", derived["games"].round(3)[0] * 100, "% of rows")
print("Scoring pts == G + A in", sql("SELECT AVG(CASE WHEN Pts = G + A THEN 1.0 ELSE 0 END) AS n FROM Scoring")["n"].round(3)[0] * 100, "% of rows")
print("--> Points and games are derived columns. We keep points % (one number) and not W, L, T, Pts.")
nl()

def duplicate_rows(name, where = "1 = 1"):
    # Rows identical to an earlier one in every original column (GROUP BY all columns)
    return int(sql(f"SELECT COALESCE(SUM(n - 1), 0) AS n FROM (SELECT COUNT(*) AS n FROM {name} WHERE {where} GROUP BY {quoted(RAW_COLUMNS[name])} HAVING COUNT(*) > 1)")["n"][0])

print("Exact duplicated rows: Teams", duplicate_rows("Teams"), "| Scoring", duplicate_rows("Scoring"), "| Coaches", duplicate_rows("Coaches"))

# Uniqueness (exact duplicate rows) of every used table and consistency of the points rule (by scope)
for scope in SCOPES:
    for name in USED:
        dq[scope, name]["duplicates"] = duplicate_rows(name, in_scope(name, scope))
    dq[scope, "Teams"]["points rule"] = sql(f"SELECT AVG(CASE WHEN Pts = 2 * W + COALESCE(T, 0) + COALESCE(OTL, 0) THEN 1.0 ELSE 0 END) AS n FROM Teams WHERE Pts IS NOT NULL AND {in_scope('Teams', scope)}")["n"][0]

# Correlation between our features: Pearson (linear) and Spearman (ranks, robust to outliers)
num = seasons[seasons["year"] >= WINDOW[0]][feat].select_dtypes("number")
fig, axes = plt.subplots(1, 2, figsize = (22, 10))
for ax, method in zip(axes, ["pearson", "spearman"]):
    corr = num.corr(method = method)
    mask = np.triu(np.ones_like(corr, dtype = bool), k = 1)
    sns.heatmap(corr, mask = mask, cmap = "RdBu_r", vmin = -1, vmax = 1, center = 0, annot = True, fmt = ".1f", annot_kws = {"size": 6}, cbar = False, ax = ax)
    ax.set_title(f"{method.capitalize()} correlation between features ({WINDOW[0]}-{WINDOW[1]})")
# FIG 05: correlation between our features
save("05_correlation_features")

corr = num.corr(method = "spearman").abs()
pairs = corr.where(np.triu(np.ones_like(corr, dtype = bool), k = 1)).stack().sort_values(ascending = False).rename("spearman").reset_index()
pairs.columns = ["feature 1", "feature 2", "spearman"]
print("\nMost correlated feature pairs (|Spearman| > 0.8):")
print(pairs[pairs["spearman"] > 0.8].round(2).to_string(index = False))
# INTERPRETATION!!!
print("--> The identified pairs of features carry almost the same information. Ridge handles it (it shares the weight),")
print("    but on other usages we should keep only one of each pair.")
nl()


section("4. Inconsistent data (rules)")
# Each rule is a query that returns the rows breaking it, so they can also be counted by table and scope (section 8)
broken = [("Teams: W > G", "Teams", sql("SELECT * FROM Teams WHERE W > G")), ("Teams: GF or GA < 0", "Teams", sql("SELECT * FROM Teams WHERE GF < 0 OR GA < 0")), ("Teams: power play goals > power play chances", "Teams", sql("SELECT * FROM Teams WHERE PPG > PPC")), ("Teams: penalty kill goals against > times short-handed", "Teams", sql("SELECT * FROM Teams WHERE PKG > PKC")), ("Scoring: player games > team games", "Scoring", sql("SELECT s.*, t.G AS team_G FROM Scoring s JOIN Teams t ON t.year = s.year AND t.tmID = s.tmID WHERE s.GP > t.G")), ("Scoring: player younger than 16 or older than 50", "Scoring", sql("SELECT s.*, m.birthYear FROM Scoring s JOIN Master m ON m.playerID = s.playerID WHERE s.year - m.birthYear < 16 OR s.year - m.birthYear > 50")), ("Goalies: goals against > shots against", "Goalies", sql("SELECT * FROM Goalies WHERE SA > 0 AND GA > SA")), ("Master: height outside 60-84 inches", "Master", sql("SELECT * FROM Master WHERE playerID IS NOT NULL AND (height < 60 OR height > 84)")), ("Master: weight outside 120-300 pounds", "Master", sql("SELECT * FROM Master WHERE playerID IS NOT NULL AND (weight < 120 OR weight > 300)")), ("Coaches: w + l + t > g", "Coaches", sql("SELECT * FROM Coaches WHERE COALESCE(w, 0) + COALESCE(l, 0) + COALESCE(t, 0) > g")), ("TeamsPost: playoff wins > playoff games", "TeamsPost", sql("SELECT * FROM TeamsPost WHERE W > G"))]
rules = pd.DataFrame([(rule, len(rows)) for rule, _, rows in broken], columns = ["rule", "rows breaking it"])
print(rules.to_string(index = False))
rules.to_csv(OUT / "inconsistency_rules.csv", index = False)
print("--> Rows that break a rule are candidates for treatment as missing data, whose relevancy is to be evaluated for each of the tasks.") # HANDLED LATER!

# Players who change team during a season (a trade, or a move to another league) have one row per team (stint) --> games add up across teams!
traded = sql("SELECT AVG(CASE WHEN teams > 1 THEN 1.0 ELSE 0 END) AS share FROM (SELECT COUNT(DISTINCT tmID) AS teams FROM Scoring GROUP BY playerID, year)")["share"][0]
print(f"Player-seasons with more than one team: {traded:.1%}")
nl()

# Validity of every used table (by scope), identifying rows breaking one of the rules above
for scope in SCOPES:
    for name in USED:
        dq[scope, name]["rule rows"] = sum(len(scoped(name, scope, rows)) for _, table, rows in broken if table == name)


section("5. Noisy data")

nhl = teams[(teams["lgID"] == "NHL") & teams["Pts"].notna()]
spread = nhl.groupby("year").agg(games = ("G", "median"), spread = ("pts_pct", "std"))
plt.figure(figsize = (8, 5))
sc = plt.scatter(spread["games"], spread["spread"], c = spread.index, cmap = "viridis")
plt.colorbar(sc, label = "season")
for y in [1994, 2005]:
    if y in spread.index:
        plt.annotate(str(y), (spread.loc[y, "games"], spread.loc[y, "spread"]))
plt.xlabel("games per team in the season")
plt.ylabel("std of points % between teams")
plt.title("Spread of points % vs length of the season (colour = season), NHL-only")
# FIG 06: noise points vs games (correlation)
save("06_noise_points_vs_games")
print(f"Correlation games vs spread: {spread['games'].corr(spread['spread']):.2f}")
# INTERPRETATION!!!
print("--> Short, old seasons have a bigger spread (fewer games = noisier standings), but 1994 (48 games) is closer to the modern seasons. The league also became more balanced over time.")
print("    Points % from different eras are therefore not directly comparable, which is a further indication towards the use of recent windows.")
nl()


section("6. Outliers")

stats = ["pts_pct", "gf_pg", "ga_pg", "pim_pg"]
labels = {"pts_pct": "points %", "gf_pg": "goals for per game", "ga_pg": "goals against per game", "pim_pg": "penalty minutes per game"}

# Box plots per decade to see if the "normal" range changes with the era
fig, axes = plt.subplots(2, 2, figsize = (15, 9))
for ax, s in zip(axes.flat, stats):
    sns.boxplot(data = teams, x = "decade", y = s, ax = ax, color = "#3E6EB5", fliersize = 3)
    ax.set(title = labels[s], xlabel = "", ylabel = "")
    ax.tick_params(axis = "x", rotation = 45)
fig.suptitle("Team stats per decade (dots = outliers of the boxplot, 1.5 IQR)")
# FIG 07: Team stats per decade
save("07_boxplots_by_decade")

# Using three strategies to identify outliers, applied to all seasons together (global) and inside each league-season (contextual)
def z_rule(x):
    return (x - x.mean()).abs() / x.std() > 3

def iqr_rule(x):
    q1, q3 = x.quantile([0.25, 0.75])
    return (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))

def robust_z_rule(x):
    mad = (x - x.median()).abs().median()
    return (0.6745 * (x - x.median()) / mad).abs() > 3.5 if mad > 0 else x * False

rows = []
for s in stats:
    x = teams[s].dropna()
    for name, rule in [("z-score", z_rule), ("IQR", iqr_rule), ("robust z (MAD)", robust_z_rule)]:
        within = teams.dropna(subset = [s]).groupby(["year", "lgID"])[s].transform(lambda v: rule(v).astype(int))
        rows.append({"stat": labels[s], "rule": name, "global": int(rule(x).sum()), "within season": int(within.sum())})
flags = pd.DataFrame(rows)
print(flags.pivot(index = "stat", columns = "rule", values = ["global", "within season"]).to_string())
# INTERPRETATION!!!
print("--> Globally, many outliers are just a different era (e.g., very high penalty minutes in the late 1980s).")
print("    Within each season, the rules flag the teams that are really unusual for their time.")
nl()

teams["pim_robust_z"] = teams.groupby(["year", "lgID"])["pim_pg"].transform(lambda v: 0.6745 * (v - v.median()) / (v - v.median()).abs().median())
plt.figure(figsize = (11, 5))
ok = teams["pim_robust_z"].abs() <= 3.5
plt.scatter(teams.loc[ok, "year"], teams.loc[ok, "pim_pg"], s = 8, color = "#8C8C8C", label = "normal for its season")
plt.scatter(teams.loc[~ok, "year"], teams.loc[~ok, "pim_pg"], s = 25, color = "#C44E52", label = "outlier within its season (|robust z| > 3.5)")
plt.ylabel("penalty minutes per game")
plt.title("Contextual outliers in penalty minutes compared with the same season")
plt.legend()
# FIG 08: contectual outliers in penalty minutes compared with the same season
save("08_contextual_outliers_pim")
print("\nMost unusual team-seasons in penalty minutes (within their season):")
print(teams.loc[teams["pim_robust_z"].abs().sort_values(ascending = False).index[:8], ["year", "lgID", "name", "G", "pim_pg", "pim_robust_z"]].round(2).to_string(index = False))
nl()

# Very short seasons: a team with a few games is not comparable with the others
short = teams[teams["G"] < 0.5 * teams.groupby(["year", "lgID"])["G"].transform("median")]
print("\nTeams that played less than half of the usual games of their league-season:")
print(short[["year", "lgID", "name", "G"]].to_string(index = False))
# INTERPRETATION!!!
print("--> These are all candidates to drop from training, as they are not comparable with regularly full seasons.")
nl()

# Multivariate outliers: isolation forest on the 4 stats, standardized inside each league-season
z = teams.dropna(subset = stats).copy()
for s in stats:
    z[s + "_z"] = z.groupby(["year", "lgID"])[s].transform(lambda v: (v - v.mean()) / v.std())
zc = [s + "_z" for s in stats]
z = z.dropna(subset = zc)
iso = IsolationForest(n_estimators = 200, contamination = 0.01, random_state = 0).fit(z[zc])
z["anomaly_score"] = -iso.score_samples(z[zc])
z["flag"] = iso.predict(z[zc]) == -1
plt.figure(figsize = (8, 6))
plt.scatter(z.loc[~z["flag"], "gf_pg_z"], z.loc[~z["flag"], "ga_pg_z"], s = 8, alpha = 0.4, color = "#8C8C8C", label = "normal")
plt.scatter(z.loc[z["flag"], "gf_pg_z"], z.loc[z["flag"], "ga_pg_z"], s = 30, color = "#C44E52", label = "isolation forest outlier (1%)")
plt.xlabel("goals for per game (standardized in the season)")
plt.ylabel("goals against per game (standardized in the season)")
plt.title("Multivariate outliers (points %, goals for/against, penalty minutes)")
plt.legend()
# FIG 09: isolation forest
save("09_isolation_forest")
print("\nTeam-seasons the isolation forest finds most unusual:")
print(z.nlargest(8, "anomaly_score")[["year", "lgID", "name", "G"] + stats].round(2).to_string(index = False))
nl()

# Players: height and weight together
plt.figure(figsize = (8, 6))
hb = plt.hexbin(players["height"], players["weight"], gridsize = 25, mincnt = 1, bins = "log", cmap = "Blues")
plt.colorbar(hb, label = "players (log)")
plt.xlabel("height (inches)")
plt.ylabel("weight (pounds)")
plt.title("Players' height vs weight")
# FIG 10: Players' height vs weight
save("10_height_weight")
print(f"\nHeight vs weight correlation: {players['height'].corr(players['weight']):.2f}")
nl()

# Accuracy of every used table (by scope), = share of measurement cells (numbers that are not codes or dates) far from the others of the same league-season (robust z > 3.5)
for scope in SCOPES:
    for name in USED:
        d = scoped(name, scope)
        meas = [c for c in d[RAW_COLUMNS[name]].select_dtypes("number").columns if c not in ("year", "stint") and not c.endswith(("Year", "Mon", "Day"))]
        flagged = 0
        for c in meas:
            x = d.dropna(subset = [c])
            groups = x.groupby(["year", "lgID"] if "lgID" in d else "year")[c] if "year" in d else [(None, x[c])]
            flagged += sum(int(robust_z_rule(v).sum()) for _, v in groups)
        dq[scope, name].update(flagged = flagged, measured = int(d[meas].notna().sum().sum()))
    dq[scope, "Teams"]["short seasons"] = len(scoped("Teams", scope, short))


section("7. Targets over time")
# To see if early data is similar to later data (can we train on older seasons?)
over_time = sql('SELECT year, COUNT(team_id) AS teams, (SUM("points_%" * "points_%") - SUM("points_%") * SUM("points_%") / COUNT("points_%")) / (COUNT("points_%") - 1) AS points_pct_spread, AVG(coach_changed_in_season) AS coach_change_rate, AVG(penalty_minutes_per_game) AS penalty_minutes_per_game FROM team_seasons WHERE "points_%" IS NOT NULL AND league = \'NHL\' GROUP BY year ORDER BY year').set_index("year")
over_time["points_pct_spread"] = np.sqrt(over_time["points_pct_spread"])
fig, axes = plt.subplots(4, 1, figsize = (12, 11), sharex = True)
for ax, (c, label) in zip(axes, [("teams", "teams in the NHL"), ("points_pct_spread", "std of points % (task a)"), ("coach_change_rate", "share of teams changing coach (task b)"), ("penalty_minutes_per_game", "penalty minutes per game (task c)")]):
    ax.plot(over_time.index, over_time[c], marker = ".")
    ax.plot(over_time.index, over_time[c].rolling(5, center = True, min_periods = 1).mean(), color = "#C44E52", label = "5-season mean")
    ax.set_ylabel(label, fontsize = 9)
    ax.axvspan(*WINDOW, color = "#4C72B0", alpha = 0.08)
axes[0].legend()
axes[-1].set_xlabel("season (blue band = seasons we train and validate on)")
fig.suptitle("NHL targets over time")
# FIG 11: targets over time
save("11_targets_over_time")
print(over_time.loc[over_time.index >= 1990].round(3).to_string())
# INTERPRETATION!!!
print("--> The targets drift (penalty minutes generally go down, the number of teams goes up), so the data is")
print("    not stationary; as such, older seasons may not represent the 2010 to 2013 landscape well enough (the testing data sope), which (again) suggests training on recent seasons.")
nl()

# Timeliness of every used table (by scope) = seasons covered and seasons missing within that time span
for scope in SCOPES:
    for name in USED:
        dq[scope, name]["years"] = set(sql(f"SELECT DISTINCT year FROM {name} WHERE {in_scope(name, scope)} AND year IS NOT NULL")["year"].astype(int)) if "year" in RAW_COLUMNS[name] else set()


title("8. Summary of the data quality dimensions")

def count(n, one, many):
    return f"{n} {one if n == 1 else many}"

def share(good, total):
    return f"{good / total:.2%}" if total else "N/A"

def summary_row(table, m):
    years = sorted(m["years"])
    span = years[-1] - years[0] + 1 if years else 0
    return {"table": table, "Uniqueness": share(m["rows"] - m["repeated keys"], m["rows"]), "Completeness": share(m["cells"] - m["empty"], m["cells"]), "Consistency": share(m["checked"] - m["inconsistent"], m["checked"]), "Validity": share(m["validated"] - m["rule rows"], m["validated"]), "Accuracy": share(m["measured"] - m["flagged"], m["measured"]), "Timeliness": share(len(years), span)}

summaries = []
for scope in SCOPES:
    per_table = {name: dq[scope, name] for name in USED}
    for name, m in per_table.items():
        # Consistency = rows checked against another table (orphans) + for Teams, the points rule
        has_reference = any(table == name for table, *_ in REFERENCES)
        m["checked"] = m["rows"] if has_reference or "points rule" in m else 0
        m["inconsistent"] = m["orphans"] + (round((1 - m["points rule"]) * m["rows"]) if "points rule" in m else 0)
        # Validity = only tables with at least one rule in section 4
        m["validated"] = m["rows"] if any(table == name for _, table, _ in broken) else 0
    together = {k: sum(m[k] for m in per_table.values()) for k in ["rows", "cells", "empty", "repeated keys", "checked", "inconsistent", "validated", "rule rows", "flagged", "measured"]}
    # A season is missing for the 8 together when most of the tables whose time span covers it lack it
    spans = {n: m["years"] for n, m in per_table.items() if m["years"]}
    first, last = min(min(y) for y in spans.values()), max(max(y) for y in spans.values())
    together["years"] = {y for y in range(first, last + 1) if sum(y in ys for ys in spans.values() if min(ys) <= y <= max(ys)) >= sum(min(ys) <= y <= max(ys) for ys in spans.values()) / 2}
    table = pd.DataFrame([summary_row("Overall (8 used tables)", together)] + [summary_row(n, m) for n, m in per_table.items()])
    print(f"\n{scope}:")
    print(table.to_string(index = False))
    table.insert(0, "scope", scope)
    summaries.append(table)
pd.concat(summaries).to_csv(OUT / "data_quality_dimensions.csv", index = False)

print(f"\nAll plots and tables saved in {cd.rel(OUT)}/.")
