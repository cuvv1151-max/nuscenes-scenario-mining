"""Freeze a blinded review and summarize decisions after unblinding."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

VALID = {"worth_retaining", "not_needed", "uncertain"}
EXCLUDED = {"scene-0556", "scene-0853"}


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write(path, fields, records):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def freeze(args):
    candidates = [
        row for row in read(args.queue)
        if row["local_images"] == "True" and row["scene_name"] not in EXCLUDED
    ]
    candidates.sort(key=lambda row: hashlib.sha256(
        ("review-v1:" + row["sample_token"]).encode()
    ).hexdigest())
    used = set()
    counts = Counter()
    key = []
    for row in candidates:
        group = row["stratum"]
        if counts[group] >= args.per_group or row["scene_token"] in used:
            continue
        used.add(row["scene_token"])
        counts[group] += 1
        key.append({k: row[k] for k in ("scene_name", "sample_token", "stratum", "distance_m")})
    if not key:
        raise ValueError("No eligible cases with local images")
    for i, row in enumerate(key, 1):
        row["case_id"] = f"R{i:02d}"
    args.out.mkdir()
    write(args.out / "answer_key.csv",
          ["case_id", "scene_name", "sample_token", "stratum", "distance_m"], key)
    write(args.out / "blind_review.csv", ["case_id", "decision", "reason"],
          [{"case_id": row["case_id"]} for row in key])
    print(dict(counts))


def summarize(args):
    key_rows = read(args.key)
    key = {row["case_id"]: row for row in key_rows}
    decisions = read(args.decisions)
    ids = [row["case_id"] for row in decisions]
    if len(key_rows) != len(key) or len(ids) != len(set(ids)) or set(ids) != set(key):
        raise ValueError("Case IDs must match the frozen key exactly, without duplicates")
    counts = Counter()
    for row in decisions:
        decision, reason = row["decision"].strip(), row["reason"].strip()
        if decision and (decision not in VALID or not reason):
            raise ValueError(f"Invalid decision or missing reason for {row['case_id']}")
        counts[key[row["case_id"]]["stratum"], decision or "pending"] += 1
    write(args.out, ["stratum", "decision", "count"], [
        dict(stratum=group, decision=decision, count=count)
        for (group, decision), count in sorted(counts.items())
    ])


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("freeze")
    prep.add_argument("--queue", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--per-group", type=int, default=5)
    prep.set_defaults(run=freeze)
    report = commands.add_parser("summarize")
    for option in ("key", "decisions", "out"):
        report.add_argument(f"--{option}", type=Path, required=True)
    report.set_defaults(run=summarize)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
