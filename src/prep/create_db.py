import shutil
import sqlite3
import sys

import pandas as pd

from utils import common_data_funcs as cd
from utils.separators import section, title, nl

TEST_TABLES = ["Teams", "Coaches", "Scoring", "Goalies", "Master"]
INDEXES = ["CREATE INDEX IF NOT EXISTS idx_teams ON Teams (year, tmID)", "CREATE INDEX IF NOT EXISTS idx_coaches ON Coaches (coachID, year)", "CREATE INDEX IF NOT EXISTS idx_scoring ON Scoring (year, tmID)", "CREATE INDEX IF NOT EXISTS idx_goalies ON Goalies (year, tmID)", "CREATE INDEX IF NOT EXISTS idx_scoring_player ON Scoring (playerID, year)", "CREATE INDEX IF NOT EXISTS idx_awards_player ON AwardsPlayers (playerID, year)"]


def add_test_rows(table, old, new):
    # the test rows in the format of the training table (all values still text!)
    extra = set(new.columns) - set(old.columns)
    if extra:
        sys.exit(f"{table}.csv of the test season has columns that are not in the training data: {extra}")
    if table == "Master":
        # people already in Master keep their row, only new people added
        ids = pd.concat([old["playerID"], old["coachID"]])
        known_ids = set(ids[ids != ""])
        has_id = (new["playerID"] != "") | (new["coachID"] != "")
        new = new[has_id & ~(new["playerID"].isin(known_ids) | new["coachID"].isin(known_ids))]
    else:
        overlap = set(new["year"]) & set(old["year"])
        if overlap:
            sys.exit(f"{table}.csv: season(s) {overlap} of the test files are already in the training data")
        if "stint" in old.columns and "stint" not in new.columns:
            new = new.assign(stint = "1")  # needed for prepare to find the starting coach for the test teams (stint = 1)
    print(f"  {table}: {len(new)} test rows added")
    return pd.concat([old, new.reindex(columns = old.columns, fill_value = "")], ignore_index = True)


title("PROVIDED DATABASES")
cd.out_dir("database")
for db in [cd.DB_TRAINING, cd.DB_ALL]:
    if db.exists():
        db.unlink()

section("Training data")
conn = sqlite3.connect(cd.DB_TRAINING)
for csv_file in sorted(cd.TRAINING_DATA.glob("*.csv")):
    df = cd.load_table(csv_file.stem)
    df.to_sql(csv_file.stem, conn, if_exists = "replace", index = False)
    print(f"  {csv_file.stem}: {len(df)} rows")
for index in INDEXES:
    conn.execute(index)
conn.commit()
conn.close()
print(f"Saved training database file to {cd.rel(cd.DB_TRAINING)}.")
nl()

section("Test season")
test_files = [t for t in TEST_TABLES if (cd.TESTING_DATA / f"{t}.csv").exists()]
if not test_files:
    shutil.copy(cd.DB_TRAINING, cd.DB_ALL)
    nl()
    print(f"  No files in {cd.rel(cd.TESTING_DATA)}: {cd.DB_ALL.name} = training data only (build_analysis_tables.py adds placeholder seasons so the scripts can run)")
else:
    missing = sorted(set(TEST_TABLES) - set(test_files))
    if missing:
        sys.exit(f"  Test season incomplete: {missing} missing in {cd.rel(cd.TESTING_DATA)}.")
    shutil.copy(cd.DB_TRAINING, cd.DB_ALL)
    conn = sqlite3.connect(cd.DB_ALL)
    for table in TEST_TABLES:
        merged = add_test_rows(table, cd.read_raw(cd.TRAINING_DATA / f"{table}.csv"), cd.read_raw(cd.TESTING_DATA / f"{table}.csv"))
        cd.typed(merged).to_sql(table, conn, if_exists = "replace", index = False)
    for index in INDEXES:
        conn.execute(index)
    conn.commit()
    conn.close()
    seasons = cd.run_sql_query("SELECT DISTINCT year FROM Teams WHERE Pts IS NULL", db = cd.DB_ALL)["year"].tolist()
    print(f"  Test season(s) without results: {seasons}.")
print(f"Saved testing database file to {cd.rel(cd.DB_ALL)}.")
nl()
