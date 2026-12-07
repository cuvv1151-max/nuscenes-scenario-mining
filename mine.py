import argparse
import csv
import json
from pathlib import Path

from pyspark.sql import SparkSession

SCHEMAS = {
    "scene": "token STRING, name STRING, description STRING",
    "sample": "token STRING, scene_token STRING, timestamp LONG",
    "sample_annotation": (
        "token STRING, sample_token STRING, instance_token STRING, "
        "visibility_token STRING, num_lidar_pts LONG"
    ),
    "instance": "token STRING, category_token STRING",
    "category": "token STRING, name STRING",
}


def export(path, frame):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(frame.columns)
        writer.writerows(frame.toLocalIterator())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument(
        "--source", choices=["synthetic", "nuscenes-mini", "nuscenes-trainval"], required=True
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    for table in SCHEMAS:
        if not (args.metadata / f"{table}.json").is_file():
            parser.error(f"Missing {table}.json in {args.metadata}")

    spark = (
        SparkSession.builder.master("local[2]").appName("SceneMining")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        for table, schema in SCHEMAS.items():
            path = (args.metadata / f"{table}.json").resolve().as_uri()
            spark.read.schema(schema).option("multiLine", True).option(
                "mode", "FAILFAST"
            ).json(path).createOrReplaceTempView(table)
        sql = Path(__file__).with_name("rules.sql").read_text(encoding="utf-8")
        evidence = spark.sql(sql).cache()
        evidence.createOrReplaceTempView("evidence")
        hits = spark.sql("""
            SELECT rule, scene_token, scene_name, COUNT(*) AS matched_samples
            FROM evidence GROUP BY rule, scene_token, scene_name
            ORDER BY rule, matched_samples DESC, scene_token
        """)
        hits.createOrReplaceTempView("hits")
        review = spark.sql("""
            SELECT rule, scene_token, scene_name, sample_token, annotation_tokens,
                   'pending' AS status, '' AS reviewer, '' AS notes
            FROM (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY rule, scene_token ORDER BY timestamp, sample_token
                ) AS row_num
                FROM evidence
            ) WHERE row_num = 1 ORDER BY rule, scene_token
        """)
        stats = spark.sql("""
            WITH rules AS (
                SELECT 'pedestrian_and_car_v1' AS rule
                UNION ALL SELECT 'low_visibility_pedestrian_v1'
            )
            SELECT rules.rule, (SELECT COUNT(*) FROM scene) AS total_scenes,
                   (SELECT COUNT(*) FROM sample) AS total_samples,
                   (SELECT COUNT(*) FROM sample_annotation) AS total_annotations,
                   COUNT(hits.scene_token) AS matched_scenes,
                   COALESCE(SUM(hits.matched_samples), 0) AS matched_samples
            FROM rules LEFT JOIN hits ON rules.rule = hits.rule
            GROUP BY rules.rule ORDER BY rules.rule
        """)
        args.out.mkdir(parents=True)
        for name, frame in [("evidence", evidence), ("scene_hits", hits),
                            ("review", review), ("stats", stats)]:
            export(args.out / f"{name}.csv", frame)
        (args.out / "run.json").write_text(json.dumps({
            "source": args.source, "spark": spark.version,
            "metadata": str(args.metadata),
        }, indent=2), encoding="utf-8")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
