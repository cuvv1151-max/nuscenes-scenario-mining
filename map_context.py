"""Look up nuScenes semantic map layers for the traced object centers."""
import argparse
import csv
import json
from pathlib import Path

from project_centers import records

LAYERS = ["walkway", "ped_crossing", "drivable_area", "lane", "lane_connector"]


def index(path):
    return {row["token"]: row for row in json.loads(path.read_text(encoding="utf-8"))}


class SemanticMap:
    def __init__(self, path):
        from shapely import Polygon, STRtree

        data = json.loads(path.read_text(encoding="utf-8"))
        nodes = {n["token"]: (n["x"], n["y"]) for n in data["node"]}
        polygons = {p["token"]: p for p in data["polygon"]}
        self.layers = {}
        for layer in LAYERS:
            tokens, shapes = [], []
            for row in data[layer]:
                refs = row["polygon_tokens"] if layer == "drivable_area" else [row["polygon_token"]]
                for token in refs:
                    polygon = polygons[token]
                    shell = [nodes[n] for n in polygon["exterior_node_tokens"]]
                    holes = [[nodes[n] for n in hole["node_tokens"]] for hole in polygon["holes"]]
                    shapes.append(Polygon(shell, holes))
                    tokens.append(row["token"])
            self.layers[layer] = tokens, STRtree(shapes)

    def lookup(self, x, y):
        from shapely import Point

        point = Point(x, y)
        matches = {layer: "|".join(sorted({tokens[i] for i in tree.query(
            point, predicate="intersects")}))
            for layer, (tokens, tree) in self.layers.items()}
        _, crossings = self.layers["ped_crossing"]
        if len(crossings.geometries):
            matches["nearest_crossing_m"] = point.distance(crossings.geometries[crossings.nearest(point)])
        return matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataroot", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.trace.open(newline="", encoding="utf-8") as file:
        trace = list(csv.DictReader(file))
    anchors = {row["anchor"] for row in trace}
    with args.pairs.open(newline="", encoding="utf-8") as file:
        pairs = {row["sample_token"]: row for row in csv.DictReader(file)
                 if row["sample_token"] in anchors}
    scenes = index(args.metadata / "scene.json")
    logs = index(args.metadata / "log.json")
    locations = {anchor: logs[scenes[pair["scene_token"]]["log_token"]]["location"]
                 for anchor, pair in pairs.items()}
    expansion = args.dataroot / "maps" / "expansion"
    available = {location for location in locations.values()
                 if (expansion / f"{location}.json").is_file()}
    maps = {name: SemanticMap(expansion / f"{name}.json") for name in sorted(available)}
    tokens = {row[f"{role}_token"] for row in pairs.values()
              for role in ("pedestrian", "car")}
    annotation = {r["token"]: r for r in records(
        args.metadata / "sample_annotation.json", "token", tokens)}
    fields = ["scene", "sample", "offset_s", "location", "role", "x", "y",
              "lookup_status", *LAYERS, "nearest_crossing_m"]
    with args.out.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in trace:
            anchor = row["anchor"]
            location = locations[anchor]
            for role, prefix in (("pedestrian", "ped"), ("car", "car")):
                result = {key: row[key] for key in ("scene", "sample", "offset_s")}
                result.update(location=location, role=role)
                delta = row[f"{prefix}_dx_m"], row[f"{prefix}_dy_m"]
                if not all(delta):
                    result["lookup_status"] = "missing_annotation"
                else:
                    token = pairs[anchor][f"{role}_token"]
                    origin = annotation[token]["translation"]
                    x, y = (origin[i] + float(delta[i]) for i in range(2))
                    result.update(x=x, y=y, lookup_status="missing_map")
                    if location in maps:
                        result.update(maps[location].lookup(x, y))
                        result["lookup_status"] = "checked"
                writer.writerow(result)


if __name__ == "__main__":
    main()
