import sqlite3

import pandas as pd

from utils import common_data_funcs as cd
from utils.separators import section, title, nl

title("Building initial analysis tables")

conn = sqlite3.connect(cd.DB_ALL)
# Before test data are added (and so that every script can run), the 4 seasons after the last one are added as placeholders, with copies of that season's teams w/ empty results
LAST_YEAR = conn.execute("SELECT MAX(year) FROM Teams").fetchone()[0]
# If the last season has no results, it is the test season, so no placeholders are added
HAS_TEST_SEASON = conn.execute("SELECT COUNT(*) FROM Teams WHERE year = ? AND Pts IS NULL", (LAST_YEAR,)).fetchone()[0] > 0
NEXT_YEARS = [] if HAS_TEST_SEASON else range(LAST_YEAR + 1, LAST_YEAR + 5)

section("1. team_seasons.csv: one row per team and season pair")
copies = "\nUNION ALL\n".join(f"""
SELECT {y}, lgID, tmID, franchID, confID, divID, name, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
FROM Teams
WHERE lgID = 'NHL' AND year = {LAST_YEAR}""" for y in NEXT_YEARS)
union = "UNION ALL\n" + copies if NEXT_YEARS else ""

conn.executescript(f"""
DROP TABLE IF EXISTS team_stats;
CREATE TEMP TABLE team_stats AS
SELECT year, lgID, tmID, franchID, confID, divID, name, G, W, Pts, GF, GA, rank, playoff, PIM,
       GF - GA AS goal_diff,
       Pts * 1.0 / (2 * G) AS pts_pct,
       GF * 1.0 / G AS gf_pg,
       GA * 1.0 / G AS ga_pg,
       PPG * 1.0 / PPC AS pp_pct,
       1 - PKG * 1.0 / PKC AS pk_pct,
       PIM * 1.0 / G AS pim_pg,
       playoff IS NOT NULL AS made_playoffs
FROM Teams
{union};

-- Seasons we have results for
DROP TABLE IF EXISTS known_seasons;
CREATE TEMP TABLE known_seasons AS
SELECT DISTINCT year FROM team_stats WHERE Pts IS NOT NULL;

-- For each season, the season before it that we have data for
DROP TABLE IF EXISTS prev_season;
CREATE TEMP TABLE prev_season AS
SELECT y.year, (SELECT MAX(k.year) FROM known_seasons k WHERE k.year < y.year) AS prev_year
FROM (SELECT DISTINCT year FROM team_stats) y;
""")

# Players on each season and each of their stats from the previous season; only each player's FIRST team of the season, because player trading is unknown before the start of a season
conn.executescript("""
DROP TABLE IF EXISTS player_year;
CREATE TEMP TABLE player_year AS
SELECT playerID, year, SUM(GP) AS GP, SUM(G) AS G, SUM(Pts) AS Pts, SUM(PIM) AS PIM
FROM Scoring
GROUP BY playerID, year;

DROP TABLE IF EXISTS roster;
CREATE TEMP TABLE roster AS
SELECT DISTINCT s.playerID, s.year, s.tmID, p.prev_year
FROM Scoring s
JOIN prev_season p ON p.year = s.year
WHERE s.stint = 1;  -- NEW: starting team only

DROP TABLE IF EXISTS roster_players;
CREATE TEMP TABLE roster_players AS
    SELECT r.year, r.tmID, r.playerID,
           r.year - m.birthYear AS age,
           m.height, m.weight,  -- as in Master (missing for some players before 1980): clean_analysis_tables.py fills them
           last.GP AS last_GP, last.G AS last_G, last.Pts AS last_Pts, last.PIM AS last_PIM,
           ROW_NUMBER() OVER (PARTITION BY r.year, r.tmID ORDER BY last.Pts DESC) AS pts_order,
           (SELECT COUNT(*) FROM AwardsPlayers a WHERE a.playerID = r.playerID AND a.year < r.year) AS awards
    FROM roster r
    LEFT JOIN Master m ON m.playerID = r.playerID
    LEFT JOIN player_year last ON last.playerID = r.playerID AND last.year = r.prev_year;

-- The 18 players of each team used for the team features
DROP TABLE IF EXISTS team_players;
CREATE TABLE team_players AS
SELECT year, tmID, playerID FROM roster_players WHERE pts_order <= 18;

DROP TABLE IF EXISTS player_stats;
CREATE TEMP TABLE player_stats AS
SELECT year, tmID,
       AVG(age) AS avg_age,
       AVG(height) AS avg_height,
       AVG(weight) AS avg_weight,
       COALESCE(SUM(last_Pts), 0) AS last_season_pts,
       AVG(CASE WHEN pts_order <= 3 AND last_GP > 0 THEN last_Pts * 1.0 / last_GP END) AS top3_pts_pg,
       SUM(last_G >= 20) AS n_20_goal_players,
       SUM(awards) AS player_awards,
       SUM(last_PIM) * 1.0 / NULLIF(SUM(last_GP), 0) AS players_pim_pg
FROM roster_players
WHERE pts_order <= 18
GROUP BY year, tmID;

DROP TABLE IF EXISTS goalie_stats;
CREATE TEMP TABLE goalie_stats AS
WITH goalie_year AS (
    SELECT playerID, year, SUM(GA) AS GA, SUM(SA) AS SA, SUM(Min) AS Min
    FROM Goalies
    GROUP BY playerID, year
),
goalie_roster AS (
    SELECT DISTINCT g.playerID, g.year, g.tmID, p.prev_year
    FROM Goalies g
    JOIN prev_season p ON p.year = g.year
    WHERE g.stint = 1  -- NEW: starting team only (same reason as the skaters)
)
SELECT r.year, r.tmID,
       1 - SUM(CASE WHEN last.SA > 0 THEN last.GA END) * 1.0
         / SUM(CASE WHEN last.SA > 0 THEN last.SA END) AS goalie_save_pct,
       SUM(CASE WHEN last.Min > 0 THEN last.GA END) * 60.0
         / SUM(CASE WHEN last.Min > 0 THEN last.Min END) AS goalie_gaa
FROM goalie_roster r
JOIN goalie_year last ON last.playerID = r.playerID AND last.year = r.prev_year
GROUP BY r.year, r.tmID;
""")


# A team that keeps its core players likely keeps its "quality" (good or bad); a team that lost its scorers likely will perform worse
conn.executescript("""
DROP TABLE IF EXISTS continuity;
CREATE TEMP TABLE continuity AS
WITH franchise_points AS (   -- Points of each player for each franchise (franchise bc a team may change name, keeping franchID, but it's still the same team) in each season
    SELECT s.playerID, s.year, t.franchID, SUM(s.Pts) AS Pts
    FROM Scoring s
    JOIN Teams t ON t.year = s.year AND t.tmID = s.tmID
    GROUP BY s.playerID, s.year, t.franchID
),
franchise_total AS (
    SELECT year, franchID, SUM(Pts) AS Pts FROM franchise_points GROUP BY year, franchID
)
SELECT r.year, r.tmID, SUM(fp.Pts) * 1.0 / NULLIF(MAX(ft.Pts), 0) AS returning_pts_share
FROM roster r
JOIN team_stats ts ON ts.year = r.year AND ts.tmID = r.tmID
JOIN franchise_points fp ON fp.playerID = r.playerID AND fp.year = r.prev_year AND fp.franchID = ts.franchID
JOIN franchise_total ft ON ft.year = r.prev_year AND ft.franchID = ts.franchID
GROUP BY r.year, r.tmID;
""")

# Playoff wins of each team and season (a team that missed the playoffs has no row, so 0 wins)
conn.executescript("""
DROP TABLE IF EXISTS playoff_wins;
CREATE TEMP TABLE playoff_wins AS
SELECT year, tmID, W AS playoff_wins
FROM TeamsPost;
""")

# first_coach = the coach at the start of the season, last_coach = the coach at the end. A stint above 1 means the team changed coach during the season [the target of task b)]
conn.executescript("""
DROP TABLE IF EXISTS coach_season;
CREATE TEMP TABLE coach_season AS
WITH c AS (SELECT * FROM Coaches),
     stints AS (SELECT year, tmID, MAX(stint) AS max_stint FROM c GROUP BY year, tmID)
SELECT st.year, st.tmID, st.max_stint,
       (SELECT MIN(coachID) FROM c WHERE c.year = st.year AND c.tmID = st.tmID AND c.stint = 1) AS first_coach,
       (SELECT MIN(coachID) FROM c WHERE c.year = st.year AND c.tmID = st.tmID AND c.stint = st.max_stint) AS last_coach
FROM stints st;
""")


# Teams are ranked inside the appropriate group: one ranking per division when the division is known, per conference when only the conference is known, else one ranking of the whole league
# Each league (NHL, etc etc) is ranked on its own, by points, then wins, then goal difference
# "Last season" = the last season with results of the same franchise (again bc of team changes but keeping the same franchID)
query = f"""
WITH seasons AS (
    SELECT t.*, p.avg_age, p.avg_height, p.avg_weight, p.last_season_pts, p.top3_pts_pg,
           p.n_20_goal_players, p.player_awards, p.players_pim_pg,
           g.goalie_save_pct, g.goalie_gaa, co.returning_pts_share,
           COALESCE(pw.playoff_wins, 0) AS playoff_wins,
           c.max_stint, c.first_coach, c.last_coach,
           CASE WHEN t.divID IS NOT NULL THEN COALESCE(t.confID, '') || '/' || t.divID
                ELSE COALESCE(t.confID, '') END AS group_key
    FROM team_stats t
    LEFT JOIN player_stats p ON p.year = t.year AND p.tmID = t.tmID
    LEFT JOIN goalie_stats g ON g.year = t.year AND g.tmID = t.tmID
    LEFT JOIN continuity co ON co.year = t.year AND co.tmID = t.tmID
    LEFT JOIN playoff_wins pw ON pw.year = t.year AND pw.tmID = t.tmID
    LEFT JOIN coach_season c ON c.year = t.year AND c.tmID = t.tmID
),
ranked AS (
    SELECT *,
           CASE WHEN Pts IS NOT NULL THEN
               ROW_NUMBER() OVER (PARTITION BY year, lgID, group_key ORDER BY Pts DESC, W DESC, goal_diff DESC)
           END AS group_rank,
           COUNT(*) OVER (PARTITION BY year, lgID, group_key) AS group_teams
    FROM seasons
),
known AS (
    SELECT *,
           (group_rank - 1.0) / (group_teams - 1) AS rank_norm,
           LAG(pts_pct) OVER w AS lag_pts_pct,
           AVG(pts_pct) OVER (w ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS last3_pts_pct,
           AVG(pim_pg) OVER (w ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS last3_pim_pg,
           AVG(pim_pg) OVER (PARTITION BY year, lgID) AS league_pim_pg
    FROM ranked
    WHERE Pts IS NOT NULL
    WINDOW w AS (PARTITION BY franchID ORDER BY year)
),
with_prev AS (
    SELECT s.*,
           k.pts_pct AS prev_pts_pct,
           k.last3_pts_pct AS avg3_pts_pct,
           k.pts_pct - k.lag_pts_pct AS pts_pct_trend,
           k.rank_norm AS prev_rank_norm,
           k.gf_pg AS prev_gf_pg,
           k.ga_pg AS prev_ga_pg,
           k.pp_pct AS prev_pp_pct,
           k.pk_pct AS prev_pk_pct,
           k.pim_pg AS prev_pim_pg,
           k.last3_pim_pg AS avg3_pim_pg,
           k.league_pim_pg AS prev_league_pim_pg,
           k.made_playoffs AS prev_made_playoffs,
           k.playoff_wins AS prev_playoff_wins,
           k.max_stint > 1 AS prev_coach_changed,
           k.last_coach AS prev_last_coach,
           k.year AS prev_year
    FROM ranked s
    LEFT JOIN known k ON k.franchID = s.franchID
        AND k.year = (SELECT MAX(k2.year) FROM known k2 WHERE k2.franchID = s.franchID AND k2.year < s.year)
)
SELECT
    year, lgID, franchID, tmID, name,
    -- Full name from abbrev, or the value as it is if it is not there
    COALESCE(conf.Fullname, s.confID) AS conference,
    COALESCE(div.Fullname, s.divID) AS division,
    CASE WHEN s.divID IS NOT NULL AND s.confID IS NOT NULL
             THEN COALESCE(conf.Fullname, s.confID) || ' - ' || COALESCE(div.Fullname, s.divID)
         WHEN s.divID IS NOT NULL THEN COALESCE(div.Fullname, s.divID)
         WHEN s.confID IS NOT NULL THEN COALESCE(conf.Fullname, s.confID)
         ELSE lgID || ' (all teams)'
    END AS ranking_group,

    -- Targets
    pts_pct, Pts, G, W, goal_diff,
    group_rank,
    (group_rank - 1.0) / (group_teams - 1) AS rank_norm,  -- 0 = first, 1 = last
    -- The coach-change target is empty for a season without results, because if not then <more than one stint> would be 0 for every team and taken asn an actual result of "no team changed coaches"
    CASE WHEN Pts IS NOT NULL THEN max_stint > 1 END AS coach_changed,
    PIM, pim_pg,

    prev_pts_pct, avg3_pts_pct, pts_pct_trend,
    prev_rank_norm, prev_gf_pg, prev_ga_pg, prev_pp_pct, prev_pk_pct, prev_pim_pg,
    avg3_pim_pg, prev_league_pim_pg,
    prev_made_playoffs, prev_playoff_wins,

    -- Division strength = mean points % last season of the OTHER teams of the ranking group (a team plays its division rivals most often and is ranked against them, so the same team finishes lower in a strong division)
    (SUM(prev_pts_pct) OVER division - COALESCE(prev_pts_pct, 0)) / NULLIF(COUNT(prev_pts_pct) OVER division - (prev_pts_pct IS NOT NULL), 0) AS div_rivals_prev_pts_pct,

    -- Players of this season with their stats from the season before
    avg_age, avg_height, avg_weight, last_season_pts, top3_pts_pg, n_20_goal_players,
    player_awards, players_pim_pg, goalie_save_pct, goalie_gaa, returning_pts_share,

    -- Coach at the start of the season (career stats only from seasons before)
    first_coach AS coach,
    first_coach != prev_last_coach AS coach_new,
    prev_coach_changed,
    (SELECT COUNT(DISTINCT c.year) FROM Coaches c JOIN Teams t ON t.year = c.year AND t.tmID = c.tmID
     WHERE c.coachID = s.first_coach AND t.franchID = s.franchID AND c.year < s.year) AS coach_seasons_with_team,
    (SELECT COUNT(DISTINCT year) FROM Coaches WHERE coachID = s.first_coach AND year < s.year) AS coach_seasons,
    (SELECT SUM(w) * 1.0 / SUM(g) FROM Coaches WHERE coachID = s.first_coach AND year < s.year) AS coach_win_pct,
    (SELECT COALESCE(SUM(postw), 0) FROM Coaches WHERE coachID = s.first_coach AND year < s.year) AS coach_playoff_wins,
    (SELECT COUNT(*) FROM AwardsCoaches WHERE coachID = s.first_coach AND year < s.year) AS coach_awards,

    -- What makes a coach likely to be fired during the season:
    -- 1. The team's record under this coach last season (empty if they were not its coach): a coach who just had a bad season with the team will likely still perform bad
    (SELECT SUM(c.w) * 1.0 / SUM(c.g) FROM Coaches c JOIN Teams t ON t.year = c.year AND t.tmID = c.tmID
     WHERE c.coachID = s.first_coach AND t.franchID = s.franchID AND c.year = s.prev_year) AS coach_prev_win_pct_team,
    -- 2. If the coach took over during last season: a mid-season replacement who kept the job is less secure than a coach at the start of the season (may perform worse)
    s.prev_coach_changed AND s.first_coach = s.prev_last_coach AS coach_midseason_hire,
    -- 3. Franchise instability: number of different coaches the franchise used in the 5 seasons before (owners that fire a lot will likely fire again cof cof Man United)
    (SELECT COUNT(DISTINCT c.coachID) FROM Coaches c JOIN Teams t ON t.year = c.year AND t.tmID = c.tmID
     WHERE t.franchID = s.franchID AND c.year BETWEEN s.year - 5 AND s.year - 1) AS franchise_coaches_5y

FROM with_prev s
LEFT JOIN abbrev conf ON conf.Type = 'Conference' AND conf.Code = s.confID
LEFT JOIN abbrev div ON div.Type = 'Division' AND div.Code = s.divID
WINDOW division AS (PARTITION BY s.year, s.lgID, s.group_key)
ORDER BY year, lgID, ranking_group, group_rank
"""

df = pd.read_sql(query, conn)

# Renames to make stuff easier to read
RENAME_GENERAL = {"lgID": "league", "franchID": "franchise_id", "tmID": "team_id", "name": "team"}
RENAME_TARGETS = {"pts_pct": "points_%", "Pts": "points", "G": "games", "W": "wins", "goal_diff": "goal_difference", "group_rank": "rank_in_group", "rank_norm": "rank_0_to_1", "coach_changed": "coach_changed_in_season", "PIM": "penalty_minutes", "pim_pg": "penalty_minutes_per_game"}
RENAME_TEAM_LAST_SEASON = {"prev_pts_pct": "last_season_points_%", "avg3_pts_pct": "last_3_seasons_points_%", "pts_pct_trend": "last_season_points_%_change", "prev_rank_norm": "last_season_rank_0_to_1", "prev_gf_pg": "last_season_goals_for_per_game", "prev_ga_pg": "last_season_goals_against_per_game", "prev_pp_pct": "last_season_power_play_%", "prev_pk_pct": "last_season_penalty_kill_%", "prev_pim_pg": "last_season_penalty_minutes_per_game", "avg3_pim_pg": "last_3_seasons_penalty_minutes_per_game", "prev_league_pim_pg": "last_season_league_penalty_minutes_per_game", "prev_made_playoffs": "last_season_made_playoffs", "prev_playoff_wins": "last_season_playoff_wins", "div_rivals_prev_pts_pct": "last_season_division_rivals_points_%"}
RENAME_PLAYERS = {"avg_age": "players_avg_age", "avg_height": "players_avg_height", "avg_weight": "players_avg_weight", "last_season_pts": "players_last_season_points", "top3_pts_pg": "top3_players_points_per_game", "n_20_goal_players": "players_with_20_goals", "player_awards": "players_awards", "players_pim_pg": "players_last_season_penalty_minutes_per_game", "goalie_save_pct": "goalies_last_season_save_%", "goalie_gaa": "goalies_last_season_goals_against_per_60", "returning_pts_share": "players_returning_points_%"}  # players
RENAME_COACH = {"coach": "coach_id", "coach_new": "coach_new_this_season", "prev_coach_changed": "last_season_coach_changed", "coach_seasons": "coach_seasons_total", "coach_win_pct": "coach_win_%", "coach_prev_win_pct_team": "coach_last_season_win_%_with_team", "coach_midseason_hire": "coach_hired_during_last_season", "franchise_coaches_5y": "last_5_seasons_coaches_used"}
df = df.rename(columns = {**RENAME_GENERAL, **RENAME_TARGETS, **RENAME_TEAM_LAST_SEASON, **RENAME_PLAYERS, **RENAME_COACH})

# Yes/no columns and counts as whole numbers, rest with 3 decimal places
whole_numbers = ["points", "games", "wins", "goal_difference", "rank_in_group", "coach_changed_in_season", "coach_hired_during_last_season", "last_5_seasons_coaches_used", "penalty_minutes", "last_season_made_playoffs", "last_season_playoff_wins", "players_last_season_points", "players_with_20_goals", "players_awards", "coach_new_this_season", "last_season_coach_changed", "coach_seasons_with_team", "coach_seasons_total", "coach_playoff_wins", "coach_awards"]
df[whole_numbers] = df[whole_numbers].astype("Int64")
df = df.round(3)

conn.close()
# Training database gets only the seasons with results
conn = sqlite3.connect(cd.DB_TRAINING)
df[df["points_%"].notna()].to_sql("team_seasons", conn, if_exists = "replace", index = False)
conn.close()

cd.PREPARED.mkdir(parents = True, exist_ok = True)
df.to_csv(cd.PREPARED / "team_seasons_raw.csv", index = False)

print(f"Saved table to file {cd.rel(cd.PREPARED / 'team_seasons_raw.csv')}.")
print(f"Table includes {df.shape[0]} rows and {df.shape[1]} columns.")
print("Seasons:", df["year"].min(), "to", df["year"].max(), "| Seasons without results:", [int(y) for y in sorted(df.loc[df["points_%"].isna(), "year"].unique())])
nl()
print("Missing values per column:")
print(df.isna().sum()[df.isna().sum() > 0])
nl()


section("2. player_seasons.csv: one row per player and season pair")
FIRST_YEAR = 1985  # Rows start from 1985 because the development season 1995 can then be trained on the 9 seasons before it

conn = sqlite3.connect(cd.DB_ALL)
conn.executescript("""
DROP TABLE IF EXISTS known_nhl;
CREATE TEMP TABLE known_nhl AS              -- NHL seasons with results, in order
SELECT year, ROW_NUMBER() OVER (ORDER BY year) AS n
FROM (SELECT DISTINCT year FROM Teams WHERE lgID = 'NHL' AND Pts IS NOT NULL);

DROP TABLE IF EXISTS player_totals;
CREATE TEMP TABLE player_totals AS          -- one row per player and season, all his NHL teams
SELECT playerID, year, SUM(PIM) AS pim, SUM(GP) AS gp, COUNT(*) AS stints,
       SUM(G) AS g, SUM(A) AS a, SUM(Pts) AS pts, SUM("+/-") AS plus_minus,
       SUM(COALESCE(PPG, 0) + COALESCE(PPA, 0)) AS pp_points, SUM(COALESCE(SHG, 0) + COALESCE(SHA, 0)) AS sh_points,
       SUM(SOG) AS shots
FROM Scoring
WHERE lgID = 'NHL'
GROUP BY playerID, year;
CREATE INDEX ix_player_totals ON player_totals (playerID, year);  -- the history look-ups below use it

DROP TABLE IF EXISTS player_last_franchise;
CREATE TEMP TABLE player_last_franchise AS  -- franchise of his LAST team in each season
SELECT s.playerID, s.year, t.franchID
FROM Scoring s JOIN Teams t ON t.year = s.year AND t.tmID = s.tmID
WHERE s.lgID = 'NHL'
  AND s.stint = (SELECT MAX(s2.stint) FROM Scoring s2 WHERE s2.playerID = s.playerID AND s2.year = s.year
                 AND s2.lgID = 'NHL');
CREATE INDEX ix_player_last_franchise ON player_last_franchise (playerID, year);

DROP TABLE IF EXISTS team_pim;
CREATE TEMP TABLE team_pim AS               -- penalty minutes per game of each team and of the league
SELECT year, franchID, PIM * 1.0 / G AS team_pim_pg,
       SUM(PIM) OVER (PARTITION BY year) * 1.0 / SUM(G) OVER (PARTITION BY year) AS league_pim_pg
FROM Teams
WHERE lgID = 'NHL' AND Pts IS NOT NULL;

DROP TABLE IF EXISTS player_start;
CREATE TEMP TABLE player_start AS           -- the team he starts the season with, in any league: the training seasons from 1985 are all NHL, and a test season in another league still gets its players
SELECT playerID, year, tmID, pos, PIM AS pim_start_team
FROM Scoring
WHERE stint = 1;
""")

query = f"""
WITH ctx AS (
    -- For each season, what's the number of known seasons before it (n of the last known one)
    SELECT st.*,
           (SELECT MAX(k.n) FROM known_nhl k WHERE k.year < st.year) AS n_before
    FROM player_start st
    WHERE st.year >= {FIRST_YEAR}
)
SELECT
    c.playerID, c.year, c.tmID AS team_id, t.franchID, t.name AS team,
    m.firstName || ' ' || m.lastName AS name,  -- for the predictions slide only
    COALESCE(c.pos, m.pos) AS position,

    -- Target and end-of-season information
    tot.pim, tot.gp, c.pim_start_team, tot.stints,

    -- Player's last known season
    (SELECT h.pim FROM player_totals h JOIN known_nhl k ON k.year = h.year
     WHERE h.playerID = c.playerID AND k.n = c.n_before) AS last_season_pim,
    (SELECT h.gp FROM player_totals h JOIN known_nhl k ON k.year = h.year
     WHERE h.playerID = c.playerID AND k.n = c.n_before) AS last_season_gp,

    -- Mean over the seasons a player played among the last 3 known ones
    (SELECT AVG(h.pim) FROM player_totals h JOIN known_nhl k ON k.year = h.year
     WHERE h.playerID = c.playerID AND k.n BETWEEN c.n_before - 2 AND c.n_before) AS last_3_seasons_pim,
     
    -- Whole NHL career before this season
    (SELECT SUM(h.pim) FROM player_totals h WHERE h.playerID = c.playerID AND h.year < c.year) AS career_pim,
    (SELECT SUM(h.gp) FROM player_totals h WHERE h.playerID = c.playerID AND h.year < c.year) AS career_gp,
    (SELECT COUNT(*) FROM player_totals h WHERE h.playerID = c.playerID AND h.year < c.year) AS career_seasons,

    (SELECT SUM(h.pim) * 1.0 / NULLIF(SUM(h.gp), 0) FROM player_totals h JOIN known_nhl k ON k.year = h.year
     WHERE h.playerID = c.playerID AND k.n BETWEEN c.n_before - 2 AND c.n_before) AS last_3_seasons_pim_per_game,

     (SELECT AVG(h.gp) FROM player_totals h JOIN known_nhl k ON k.year = h.year
     WHERE h.playerID = c.playerID AND k.n BETWEEN c.n_before - 2 AND c.n_before) AS last_3_seasons_gp,

    c.n_before - (SELECT MAX(k.n) FROM player_totals h JOIN known_nhl k ON k.year = h.year
                  WHERE h.playerID = c.playerID AND h.year < c.year) AS seasons_since_last_played,

    (SELECT SUM(h.pim) * 1.0 / NULLIF(SUM(h.pts), 0) FROM player_totals h
     WHERE h.playerID = c.playerID AND h.year < c.year) AS career_pim_per_point,
    
    (SELECT COUNT(*) FROM player_totals h WHERE h.playerID = c.playerID AND h.year < c.year AND h.pim >= 100)
        AS career_100_pim_seasons,

    (SELECT h.pts * 1.0 / NULLIF(h.gp, 0) FROM player_totals h JOIN known_nhl k ON k.year = h.year
     WHERE h.playerID = c.playerID AND k.n = c.n_before) AS last_season_points_per_game,
    (SELECT h.plus_minus * 1.0 / NULLIF(h.gp, 0) FROM player_totals h JOIN known_nhl k ON k.year = h.year
     WHERE h.playerID = c.playerID AND k.n = c.n_before) AS last_season_plus_minus_per_game,
    (SELECT h.pp_points * 1.0 / NULLIF(h.gp, 0) FROM player_totals h JOIN known_nhl k ON k.year = h.year
     WHERE h.playerID = c.playerID AND k.n = c.n_before) AS last_season_pp_points_per_game,
    (SELECT h.sh_points * 1.0 / NULLIF(h.gp, 0) FROM player_totals h JOIN known_nhl k ON k.year = h.year
     WHERE h.playerID = c.playerID AND k.n = c.n_before) AS last_season_sh_points_per_game,
    (SELECT h.shots * 1.0 / NULLIF(h.gp, 0) FROM player_totals h JOIN known_nhl k ON k.year = h.year
     WHERE h.playerID = c.playerID AND k.n = c.n_before) AS last_season_shots_per_game,
    (SELECT SUM(h.pts) * 1.0 / NULLIF(SUM(h.gp), 0) FROM player_totals h
     WHERE h.playerID = c.playerID AND h.year < c.year) AS career_points_per_game,

    t.franchID != (SELECT f.franchID FROM player_last_franchise f WHERE f.playerID = c.playerID
                   AND f.year = (SELECT MAX(h.year) FROM player_totals h
                                 WHERE h.playerID = c.playerID AND h.year < c.year)) AS changed_team,

    (SELECT tp.team_pim_pg / tp.league_pim_pg FROM team_pim tp JOIN known_nhl k ON k.year = tp.year
     WHERE tp.franchID = t.franchID AND k.n = c.n_before) AS team_last_season_pim_vs_league,
    (SELECT tp.league_pim_pg FROM team_pim tp JOIN known_nhl k ON k.year = tp.year
     WHERE k.n = c.n_before LIMIT 1) AS league_last_season_pim_per_game,

    c.year - m.birthYear AS age, m.height, m.weight -- Data from before the first game
FROM ctx c
LEFT JOIN player_totals tot ON tot.playerID = c.playerID AND tot.year = c.year
LEFT JOIN Teams t ON t.year = c.year AND t.tmID = c.tmID
LEFT JOIN Master m ON m.playerID = c.playerID
ORDER BY c.year, c.tmID, c.playerID
"""
df = pd.read_sql(query, conn)
conn.close()

# Position: C/L/R are forwards; a few rows have two positions ("C/L") so we keep the first one
df["position"] = df["position"].str.split("/").str[0]
df["is_goalie"] = (df["position"] == "G").astype(int)
df["is_defenceman"] = (df["position"] == "D").astype(int)
df["is_winger"] = df["position"].isin(["L", "R"]).astype(int)
# No NHL history = rookies or players that moved leagues (or whatever the term is), so they miss every historical feature except career seasons, which is 0
df["no_nhl_history"] = (df["career_seasons"] == 0).astype(int)
df.to_csv(cd.PREPARED / "player_seasons.csv", index = False)

print(f"Saved table to file {cd.rel(cd.PREPARED / 'player_seasons.csv')}.")
print(f"Table includes {len(df)} player-seasons, {df.shape[1]} columns, seasons {df['year'].min()} to {df['year'].max()}.")
print("Players per season (last 6):", df.groupby("year").size().tail(6).to_dict())
no_results = df.groupby("year")["pim"].apply(lambda s: s.isna().all())
print("Seasons without results (target empty for every player):", list(no_results[no_results].index))
played = df["pim"].notna() | no_results.reindex(df["year"]).values
print(f"Rows without regular-season stats in seasons with results: {(~played).sum()}")
nl()
