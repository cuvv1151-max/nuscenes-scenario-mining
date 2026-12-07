"""Build a queryable catalog of label versions, evidence, and review outcomes."""

import argparse
import csv
import hashlib
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE source_file (name TEXT PRIMARY KEY, sha256 TEXT NOT NULL);
CREATE TABLE label_version (version TEXT PRIMARY KEY, threshold_m REAL, method TEXT NOT NULL);
CREATE TABLE pair (
    sample_token TEXT PRIMARY KEY, scene_token TEXT NOT NULL, scene_name TEXT NOT NULL,
    timestamp_us INTEGER NOT NULL, pedestrian_token TEXT NOT NULL, car_token TEXT NOT NULL,
    distance_m REAL NOT NULL CHECK (distance_m >= 0)
);
CREATE TABLE label (
    sample_token TEXT REFERENCES pair, version TEXT REFERENCES label_version,
    matched INTEGER NOT NULL CHECK (matched IN (0, 1)), PRIMARY KEY (sample_token, version)
);
CREATE TABLE comparison_review (
    sample_token TEXT PRIMARY KEY REFERENCES pair, stratum TEXT NOT NULL,
    local_images INTEGER NOT NULL, status TEXT NOT NULL, notes TEXT NOT NULL
);
CREATE TABLE projection (
    sample_token TEXT REFERENCES pair, role TEXT, annotation_token TEXT, filename TEXT,
    pixel_x REAL, pixel_y REAL, depth_m REAL, PRIMARY KEY (sample_token, role, filename)
);
CREATE TABLE alignment_review (
    sample_token TEXT PRIMARY KEY REFERENCES comparison_review, reviewer TEXT NOT NULL,
    status TEXT NOT NULL, notes TEXT NOT NULL
);
CREATE VIEW version_summary AS
SELECT v.version, COUNT(DISTINCT p.scene_token) AS matched_scenes,
       COUNT(p.sample_token) AS matched_keyframes
FROM label_version v LEFT JOIN label l ON l.version = v.version AND l.matched = 1
LEFT JOIN pair p ON p.sample_token = l.sample_token
GROUP BY v.version;
CREATE VIEW frame_lineage AS
SELECT p.*, l.version, v.threshold_m, v.method, l.matched,
       r.stratum, r.status AS queue_status, r.notes AS queue_notes,
       a.status AS alignment_status, a.notes AS alignment_notes
FROM pair p JOIN label l USING (sample_token)
JOIN label_version v USING (version)
LEFT JOIN comparison_review r USING (sample_token)
LEFT JOIN alignment_review a USING (sample_token);
"""

VERSIONS = [
    ("cooccurrence_v1", None, "same keyframe contains a pedestrian and a passenger car"),
    *[(f"distance_v2_{n}m", n, "nearest annotated pair, global XY centers, strict threshold")
      for n in (5, 10, 15)],
]


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def build(db, args):
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO label_version VALUES (?,?,?)", VERSIONS)
    inputs = ("baseline", "pairs", "review", "projection", "alignment")
    for name in inputs:
        path = getattr(args, name)
        if path:
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            db.execute("INSERT INTO source_file VALUES (?,?)", (name, digest))

    baseline = {r["sample_token"]: r["scene_token"] for r in rows(args.baseline)
                if r["rule"] == "pedestrian_and_car_v1"}
    pairs = {}
    for r in rows(args.pairs):
        sample = r["sample_token"]
        distance = float(r["distance_m"])
        db.execute("INSERT INTO pair VALUES (?,?,?,?,?,?,?)", (
            sample, r["scene_token"], r["scene_name"], int(r["timestamp"]),
            r["pedestrian_token"], r["car_token"], distance,
        ))
        pairs[sample] = r
        db.executemany("INSERT INTO label VALUES (?,?,?)", (
            (sample, version, int(limit is None or distance < limit))
            for version, limit, _ in VERSIONS
        ))
    if baseline != {s: r["scene_token"] for s, r in pairs.items()}:
        raise ValueError("Baseline and distance runs must cover the same co-occurrence frames")

    for r in rows(args.review):
        sample = r["sample_token"]
        expected = "retained_at_10m" if float(pairs[sample]["distance_m"]) < 10 else "removed_at_10m"
        if r["stratum"] != expected:
            raise ValueError(f"Incorrect review stratum for {sample}")
        db.execute("INSERT INTO comparison_review VALUES (?,?,?,?,?)", (
            sample, expected, int(r["local_images"] == "True"), r["status"], r["notes"],
        ))

    if args.projection:
        for r in rows(args.projection):
            sample, role = r["sample_token"], r["role"]
            if r["annotation_token"] != pairs[sample][f"{role}_token"]:
                raise ValueError(f"Projection token does not match {role} in {sample}")
            db.execute("INSERT INTO projection VALUES (?,?,?,?,?,?,?)", tuple(
                r[key] for key in ("sample_token", "role", "annotation_token", "filename",
                                   "pixel_x", "pixel_y", "depth_m")
            ))
    if args.alignment:
        for r in rows(args.alignment):
            sample = r["sample_token"]
            roles = db.execute("SELECT COUNT(DISTINCT role) FROM projection WHERE sample_token=?",
                               (sample,)).fetchone()[0]
            if r["status"] == "confirmed" and roles != 2:
                raise ValueError(f"Confirmed alignment lacks projections for both roles: {sample}")
            db.execute("INSERT INTO alignment_review VALUES (?,?,?,?)", (
                sample, r["reviewer"], r["status"], r["notes"],
            ))


def main():
    parser = argparse.ArgumentParser()
    for name in ("baseline", "pairs", "review", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--projection", type=Path)
    parser.add_argument("--alignment", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(":memory:") as db:
        db.execute("PRAGMA foreign_keys = ON")
        build(db, args)
        db.commit()
        args.out.touch(exist_ok=False)
        with sqlite3.connect(args.out) as out:
            db.backup(out)
        for result in db.execute("SELECT * FROM version_summary ORDER BY version"):
            print(*result, sep=",")


if __name__ == "__main__":
    main()
