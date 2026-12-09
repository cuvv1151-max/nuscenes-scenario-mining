import argparse
import csv
import json
from pathlib import Path


def records(path, field, values):
    """Read selected records from the pretty-printed nuScenes metadata files."""
    wanted = {value.encode("utf-8") for value in values}
    prefix = f'"{field}":'.encode("utf-8")
    selected = False
    parts = []
    with path.open("rb") as file:
        for line in file:
            line = line.strip()
            if line == b"{":
                parts = [line]
                selected = False
            elif line in (b"}", b"},"):
                if selected:
                    yield json.loads(b"".join(parts) + b"}")
                parts = []
            elif parts:
                parts.append(line)
                if line.startswith(prefix):
                    selected = line[len(prefix):].strip().strip(b'",') in wanted


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def inverse_pose(point, pose):
    offset = tuple(a - b for a, b in zip(point, pose["translation"]))
    w, x, y, z = pose["rotation"]
    axis = (-x, -y, -z)
    t = tuple(2 * v for v in cross(axis, offset))
    return tuple(a + w * b + c for a, b, c in zip(offset, t, cross(axis, t)))


def box_corners(annotation):
    from itertools import product

    width, length, height = annotation["size"]
    w, x, y, z = annotation["rotation"]
    rotation = {"translation": (0, 0, 0), "rotation": (w, -x, -y, -z)}
    for signs in product((-1, 1), repeat=3):
        local = tuple(sign * size / 2 for sign, size in zip(signs, (length, width, height)))
        yield tuple(a + b for a, b in zip(inverse_pose(local, rotation), annotation["translation"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--scene", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corners", action="store_true", help="Export projected box corners")
    args = parser.parse_args()
    with args.review.open(newline="", encoding="utf-8") as file:
        cases = [row for row in csv.DictReader(file) if row["scene_name"] in args.scene]
    if set(args.scene) != {row["scene_name"] for row in cases}:
        parser.error("Every requested scene must have a review row")

    meta = args.metadata
    tokens = {row[key] for row in cases for key in ("pedestrian_token", "car_token")}
    annotations = {r["token"]: r for r in records(meta / "sample_annotation.json", "token", tokens)}
    cameras = [r for r in records(meta / "sample_data.json", "sample_token",
                                  {row["sample_token"] for row in cases})
               if r["is_key_frame"] and r["filename"].startswith("samples/CAM_")]
    poses = {r["token"]: r for r in records(meta / "ego_pose.json", "token",
                                            {r["ego_pose_token"] for r in cameras})}
    calibration = {r["token"]: r for r in json.loads(
        (meta / "calibrated_sensor.json").read_text(encoding="utf-8"))}
    fields = ["scene_name", "sample_token", "role", "annotation_token", "filename",
              "pixel_x", "pixel_y", "depth_m", "width", "height"]
    if args.corners:
        fields.append("corner")
    with args.out.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in cases:
            views = [cam for cam in cameras if cam["sample_token"] == row["sample_token"]]
            if len(views) != 6:
                raise ValueError(f"Expected six camera records for {row['sample_token']}")
            for role in ("pedestrian", "car"):
                ann = annotations[row[f"{role}_token"]]
                if ann["sample_token"] != row["sample_token"]:
                    raise ValueError("Annotation and camera keyframe differ")
                for cam in views:
                    sensor = calibration[cam["calibrated_sensor_token"]]
                    world = box_corners(ann) if args.corners else [ann["translation"]]
                    projected = []
                    for corner, location in enumerate(world):
                        ego_point = inverse_pose(location, poses[cam["ego_pose_token"]])
                        point = inverse_pose(ego_point, sensor)
                        if point[2] <= 0:
                            continue
                        u, v, w = (sum(a * b for a, b in zip(line, point))
                                   for line in sensor["camera_intrinsic"])
                        x, y = u / w, v / w
                        result = dict(scene_name=row["scene_name"],
                            sample_token=row["sample_token"], role=role,
                            annotation_token=ann["token"], filename=cam["filename"],
                            pixel_x=x, pixel_y=y, depth_m=point[2],
                            width=cam["width"], height=cam["height"])
                        if args.corners:
                            result["corner"] = corner
                        projected.append(result)
                    if (args.corners and len(projected) != 8) or not any(
                        0 <= p["pixel_x"] < cam["width"] and 0 <= p["pixel_y"] < cam["height"]
                        for p in projected
                    ):
                        continue
                    writer.writerows(projected)


if __name__ == "__main__":
    main()
