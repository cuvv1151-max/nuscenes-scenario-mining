import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
tables = {
    "scene": [{"token": s, "name": f"synthetic-{s}"} for s in ["s1", "s2"]],
    "sample": [
        {"token": f"k{n}", "scene_token": scene, "timestamp": n * 500000}
        for n, scene in enumerate(["s1", "s1", "s2", "s2"], 1)
    ],
    "category": [
        {"token": "car", "name": "vehicle.car"},
        {"token": "ped", "name": "human.pedestrian.adult"},
    ],
    "instance": [
        {"token": token, "category_token": category}
        for token, category in [("i1", "car"), ("i2", "ped"), ("i3", "car"), ("i4", "ped")]
    ],
    "sample_annotation": [
        {"token": f"a{n}", "sample_token": sample, "instance_token": instance,
         "visibility_token": visibility, "num_lidar_pts": 5}
        for n, (sample, instance, visibility) in enumerate([
            ("k1", "i1", "4"), ("k1", "i2", "1"), ("k2", "i2", ""),
            ("k3", "i3", "4"), ("k4", "i4", "4"),
        ], 1)
    ],
}
for name, rows in tables.items():
    (out / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
