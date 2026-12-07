import argparse
import json
from pathlib import Path

from pyspark.sql import SparkSession

from mine import SCHEMAS, export


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    for table in SCHEMAS:
        if not (args.metadata / f"{table}.json").is_file():
            parser.error(f"Missing table: {table}")

    spark = (
        SparkSession.builder.master("local[2]").appName("PedestrianCarDistance")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        for table, schema in SCHEMAS.items():
            if table == "sample_annotation":
                schema += ", translation ARRAY<DOUBLE>"
            path = (args.metadata / f"{table}.json").resolve().as_uri()
            spark.read.schema(schema).option("multiLine", True).option(
                "mode", "FAILFAST"
            ).json(path).createOrReplaceTempView(table)

        query = Path(__file__).with_name("distance.sql").read_text(encoding="utf-8")
        nearest = spark.sql(query).cache()
        nearest.createOrReplaceTempView("nearest")
        stats = spark.sql("""
            WITH rules(rule, threshold_m) AS (VALUES
                ('cooccurrence_with_coordinates', CAST(NULL AS INT)),
                ('pedestrian_car_distance_v2_5m', 5),
                ('pedestrian_car_distance_v2_10m', 10),
                ('pedestrian_car_distance_v2_15m', 15)
            )
            SELECT rule, threshold_m,
                   (SELECT COUNT(*) FROM scene) AS total_scenes,
                   (SELECT COUNT(*) FROM sample) AS total_samples,
                   COUNT(DISTINCT n.scene_token) AS matched_scenes,
                   COUNT(n.sample_token) AS matched_samples
            FROM rules LEFT JOIN nearest n
              ON rules.threshold_m IS NULL OR n.distance_m < rules.threshold_m
            GROUP BY rule, threshold_m ORDER BY threshold_m NULLS FIRST
        """)
        scenes = spark.sql("""
            SELECT scene_name, scene_token, COUNT(*) AS paired_samples,
                   MIN(distance_m) AS min_distance_m,
                   COUNT_IF(within_5m) AS samples_within_5m,
                   COUNT_IF(within_10m) AS samples_within_10m,
                   COUNT_IF(within_15m) AS samples_within_15m
            FROM nearest GROUP BY scene_name, scene_token ORDER BY scene_name
        """)
        args.out.mkdir(parents=True)
        export(args.out / "pairs.csv", nearest.orderBy("scene_name", "timestamp", "sample_token"))
        export(args.out / "stats.csv", stats)
        export(args.out / "scene_comparison.csv", scenes)
        (args.out / "run.json").write_text(json.dumps({
            "metadata": str(args.metadata), "spark": spark.version,
            "distance": "Global XY box-center distance in meters",
            "comparison": "strictly less than threshold",
        }, indent=2), encoding="utf-8")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
