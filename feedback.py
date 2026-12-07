import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("review", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
with args.review.open(newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    fields = reader.fieldnames
    rows = list(reader)

feedback = []
seen = set()
for row in rows:
    key = (row["rule"], row["scene_token"], row["sample_token"])
    if key in seen:
        parser.error(f"Duplicate review: {key}")
    seen.add(key)
    status = row["status"].strip()
    if status == "pending":
        continue
    if status not in {"confirmed", "rejected", "uncertain"}:
        parser.error(f"Invalid status for {key}: {status}")
    if not row["reviewer"].strip() or not row["notes"].strip():
        parser.error(f"Reviewer and notes required for {key}")
    row["status"] = status
    row["action"] = {
        "confirmed": "retain_candidate",
        "rejected": "investigate_rule",
        "uncertain": "request_second_review",
    }[status]
    feedback.append(row)

with args.output.open("x", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=[*fields, "action"])
    writer.writeheader()
    writer.writerows(feedback)
