# Autonomous Driving Scenario Mining and Review

This CPU-only portfolio project uses PySpark and Spark SQL to turn nuScenes metadata into traceable scenario candidates and a human review queue.

## Results at a glance

| Experiment | Observed result |
| --- | --- |
| Trainval input | 850 scenes, 34,149 keyframes, 1,166,187 source annotations |
| Co-occurrence baseline | 777 scenes and 27,108 keyframes |
| Nearest pedestrian–car pair below 10 m | 702 scenes and 18,099 keyframes |
| Crossing proximity review | A strict 10 m crossing filter would remove two of the four worthwhile cases in the 12-frame pilot |
| Ranking review at 20 frames per method | Distance yielded 10 worthwhile frames and short-term motion yielded 11. The lists shared 19 frames |
| Six within-scene comparisons | Four pairs with neither frame useful, one with both useful, and one conditional preference |

**How a review changes the experiment.** R02 passed the 10 m rule at 9.73 m. Camera projection located the pedestrian on a walkway and the car on the roadway. The reviewer judged the paths unrelated. The follow-up added map context and showed why crossing proximity should stay an evidence field in this workflow. In D05, the reviewer preferred the motion-selected frame only if the vehicle were to reverse. This distinction is retained in the review record.

[Windows quick start](#reproduce-on-windows) · [Linux quick start](#reproduce-on-linux) · [Distance experiment](#pedestriancar-distance-experiment) · [Label lineage](#label-lineage-and-review) · [Quality checks](#quality-gate-and-cross-platform-verification)

## Data and rules

Use the [nuScenes download portal](https://www.nuscenes.org/download) to register, sign in, review the dataset terms, and download the v1.0 mini archive. Keep the archive and extracted data local. See the [official schema](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md) and [mini tutorial](https://www.nuscenes.org/tutorials/nuscenes_tutorial.html).

Spark exposes five JSON tables as SQL views. The join follows scene → sample → sample_annotation → instance → category. Each sample is an annotated keyframe. Each annotation describes one object instance in that keyframe. The annotation tokens in the output point back to the source rows.

- `pedestrian_and_car_v1` requires a pedestrian category and `vehicle.car` in the same keyframe. The rule measures co-occurrence across the annotated sample. It says nothing about proximity or interaction.
- `low_visibility_pedestrian_v1` requires a pedestrian annotation in visibility bin `1` (0–40% visibility across the camera images). Missing visibility is excluded.

## Reproduce on Windows

Install Python 3.13 and [JDK 17](https://learn.microsoft.com/en-us/java/openjdk/download-major-urls). In PowerShell, set `JAVA_HOME` to the JDK directory containing `bin/java.exe` and open this project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe fixture.py data\fixture
.\.venv\Scripts\python.exe mine.py --metadata data\fixture --source synthetic --out runs\demo
```

If the Windows wheel build fails while copying a deeply nested file, use a shorter project path and a short, writable directory for the PowerShell session's `TEMP` and `TMP`. If the Spark launcher cannot create its temporary output file, point both variables at a writable project directory before starting Python.

For official data, put the archive in `data` and run the next commands. Point `--metadata` at the folder directly containing `scene.json`, `sample.json`, `sample_annotation.json`, `instance.json`, and `category.json`.

```powershell
tar -xf data\v1.0-mini.tgz -C data
.\.venv\Scripts\python.exe mine.py --metadata data\v1.0-mini --source nuscenes-mini --out runs\mini
```

For the full annotated split, download Trainval Metadata (`v1.0-trainval_meta.tgz`) from the same portal.

```powershell
tar -xf data\v1.0-trainval_meta.tgz -C data
$env:PYSPARK_SUBMIT_ARGS = '--driver-memory 4g pyspark-shell'
.\.venv\Scripts\python.exe mine.py --metadata data\v1.0-trainval --source nuscenes-trainval --out runs\trainval
```

The Windows CPU run on Trainval processed 850 scenes, 34,149 keyframes, and 1,166,187 source annotations. The co-occurrence rule matched 777 scenes and 27,108 keyframes. The low-visibility rule matched 712 scenes and 17,533 keyframes. These are rule hit counts. An initial camera spot-check covered 24 sampled keyframes, with six confirmed co-occurrences and 18 cases marked uncertain.

## Pedestrian–car distance experiment

### Reproduce on Linux

With Python 3 and Java 17 available, set `JAVA_HOME` to the JDK installation and run from the repository directory. The commands assume the official metadata has been extracted to `data/v1.0-trainval`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export SPARK_LOCAL_IP=127.0.0.1
export PYSPARK_SUBMIT_ARGS='--driver-memory 4g pyspark-shell'
.venv/bin/python mine_distance.py --metadata data/v1.0-trainval --out runs/linux-distance-v2
```

The full Trainval distance experiment was reproduced on Ubuntu under WSL using Python 3.14.4, Java 17 and PySpark 4.0.3. Compared with Windows, all four summary rows, all 777 scene rows, and all 27,108 frame rows matched. Distances were compared with a tolerance of 1e-12 and identifiers and threshold flags matched exactly.

Run this experiment on the same full Trainval split. Spark joins pedestrians and passenger cars within each keyframe, calculates the Euclidean distance between their official 3D box centers in the global XY plane, and keeps the nearest pair per keyframe. Equal distances are resolved by annotation token. The candidate thresholds are strictly below 5, 10, or 15 meters. A missing coordinate excludes a pair from the experiment. Distance measures proximity. Interaction and collision risk require additional evidence.

```powershell
$env:PYSPARK_SUBMIT_ARGS = '--driver-memory 4g pyspark-shell'
.\.venv\Scripts\python.exe mine_distance.py --metadata data\v1.0-trainval --out runs\distance-v2
.\.venv\Scripts\python.exe distance_review.py --pairs runs\distance-v2\pairs.csv --out runs\distance-v2\review.csv
.\.venv\Scripts\python.exe feedback.py runs\distance-v2\review-edited.csv runs\distance-v2\feedback.csv
```

`pairs.csv` contains one nearest pair per eligible keyframe and the three threshold decisions. `scene_comparison.csv` and `stats.csv` report keyframe and scene coverage. The review command selects separate groups of keyframes retained or removed by the 10-meter threshold. Within each group it takes at most one keyframe per scene and uses a deterministic hash order. Pass `--image-review` with an earlier camera review CSV to include a separate quota of frames with all six local views. Prior frame notes are context. The distance pairs start pending and need object-level review.

| Rule | Matched scenes | Matched keyframes |
| --- | ---: | ---: |
| Co-occurrence baseline | 777 | 27,108 |
| Distance < 5 m | 539 | 9,334 |
| Distance < 10 m | 702 | 18,099 |
| Distance < 15 m | 734 | 22,073 |

The distance run recovered the exact same set of 27,108 baseline keyframe IDs before applying a threshold. The 10 m rule filtered out 9,009 baseline keyframes and 75 baseline scenes. It is an exploratory threshold. The comparison queue has 23 entries, including 11 with existing six-camera images.

Two objects in each example were checked by projecting their annotated centers into the original camera images. In `scene-0556`, the rear-left view shows the matched pedestrian on the sidewalk beside a white car. The pair distance is 3.02 m and the threshold retains it. In `scene-0853`, the matched pedestrian is by the sidewalk and the matched car is farther down the road. Their distance is 17.66 m and the threshold filters this keyframe. These examples illustrate the threshold decisions. Interaction labels and population-level accuracy would require additional review.

```powershell
python project_centers.py --metadata data\v1.0-trainval --review runs\distance-v2\review.csv --scene scene-0556 scene-0853 --out runs\distance-v2\case_projection.csv
```

The projection uses the pose at each camera sample and the calibrated camera intrinsics and extrinsics. The CSV records projected box centers in pixels for centers in front of the camera and inside the image. Pixel coordinates help locate objects for visual review. A projected center can still be occluded.

### Development cases for a temporal rule

Track each anchor pair by its nuScenes instance tokens over a ±2.1 s window. The trace reports offsets from the anchor in global XY and leaves the pair distance blank when either annotation is absent. This retrospective trace uses future frames for review.

```powershell
python trace_pair.py --metadata data\v1.0-trainval --pairs runs\distance-v2\pairs.csv --sample 73605b2d71b347e996af63f7e7e55fa9 e6fcfc5cd0254eee901c1bbc0a30a6ba --out runs\distance-v2\case_trajectories.csv
```

R02 started at 9.73 m and stayed between 9.71 and 9.96 m for the available paired frames over the next 1.90 s. R04 started at 9.42 m and reached 13.51 m after 0.50 s and 30.80 m after 2.05 s. R04 starts at the beginning of its scene. A rule that requires the pair to stay within 10 m for consecutive keyframes would favor R02 over R04 in these examples. These two development cases do not establish a motion or shared-road-space rule. The V2 thresholds remain the experiment baseline.

## Label lineage and review

Extract the official nuScenes Map Expansion v1.3 to the dataset's `maps` directory and install Shapely 2.2.0 in the project environment. Run the point lookup on the temporal trace:

```powershell
python map_context.py --metadata data\v1.0-trainval --dataroot data --pairs runs\distance-v2\pairs.csv --trace runs\distance-v2\case_trajectories.csv --out runs\distance-v2\case_map_context.csv
```

The lookup reports walkway, crossing, drivable area, lane and lane-connector membership at each object center. Missing annotation and missing map are explicit outcomes. The two development scenes require `singapore-onenorth.json` and `singapore-queenstown.json` under `maps/expansion`. Map membership is evidence for reviewing travel space. A point on a crossing does not establish route conflict by itself.

The v1.3 run checked 21 object positions and recorded one missing annotation. Both pedestrians stayed on the walkway at all checked keyframes and both cars were in the drivable area. At the anchor frame the pedestrian's shortest planar distance to a mapped crossing polygon was 189.49 m in R02 and 7.62 m in R04. Crossing proximity is a candidate review feature. It neither establishes route conflict nor provides evidence for selecting a threshold from these two development examples alone.

### Crossing-distance population experiment

The map query covered all 18,099 keyframes retained by the 10 m pair-distance rule. All had a measured distance from the paired pedestrian's box center to a mapped crossing polygon.

| Crossing-distance condition | Scenes | Keyframes |
| --- | ---: | ---: |
| V2 population | 702 | 18,099 |
| At most 5 m from a crossing | 320 | 3,605 |
| At most 10 m from a crossing | 389 | 5,359 |
| At most 20 m from a crossing | 466 | 8,695 |

```powershell
python map_experiment.py prepare --pairs runs\distance-v2\pairs.csv --out runs\distance-v2\map-anchors.csv
python map_context.py --metadata data\v1.0-trainval --dataroot data --pairs runs\distance-v2\pairs.csv --trace runs\distance-v2\map-anchors.csv --out runs\distance-v2\map_population.csv
python map_experiment.py summarize --context runs\distance-v2\map_population.csv --exclude runs\trainval\review_trainval_all_parts.csv runs\distance-v2\review.csv --out runs\map-experiment
```

The review design crosses two attributes: at most 10 m versus farther from a mapped crossing, and inside versus outside a mapped drivable polygon. Each group contributes three distinct scenes. Earlier review scenes are excluded in the reported run. The sample deliberately includes pedestrians on drivable surfaces away from marked crossings to challenge a proximity-only filter.

[RefAV](https://github.com/CainanD/RefAV) inspired frame and object level evidence. [K-Risk](https://github.com/benmagnifico/K-Risk) inspired linking structured events to their verification records. [DriveBench](https://github.com/worldbench/DriveBench) inspired evaluating alternatives on the same inputs and reporting results by condition. This implementation uses nuScenes and independently written Python and SQL.

Build a local SQLite catalog from the baseline, distance run, and review artifacts. When building the original comparison queue, pass the earlier camera review manifest via `--image-review` to reproduce the quota for frames with local images. The optional recorded reviews refer to the original 23-entry comparison queue. If you generated a different queue, omit `--alignment` until you have review records for that queue. Choose a fresh output path for each build.

```powershell
python label_catalog.py --baseline runs\trainval\evidence.csv --pairs runs\distance-v2\pairs.csv --review runs\distance-v2\review.csv --projection runs\distance-v2\case_projection.csv --alignment reviewed_cases.csv --out runs\distance-v2\labels.sqlite
```

```sql
SELECT * FROM version_summary;

SELECT scene_name, sample_token, pedestrian_token, car_token,
       version, threshold_m, distance_m, matched, stratum, alignment_status
FROM frame_lineage
WHERE scene_name IN ('scene-0556', 'scene-0853')
  AND alignment_status = 'confirmed'
ORDER BY scene_name, version;
```

The catalog records a SHA-256 checksum for each input artifact and associates every decision with a version and source annotation tokens. Its population is the 27,108 baseline co-occurrence keyframes. It stores 108,432 decisions across four versions and 23 comparison review entries. Two entries have confirmed object alignment in the camera images. The other 21 lack an object-level review outcome. A confirmed alignment supports the identity of the pair. Rule usefulness, interaction labels, and model accuracy require separate validation.

### Blinded review pilot

Freeze a deterministic sample from the comparison queue, restricted to cases with six local camera views and excluding the two demonstration scenes. The first pilot contains nine frames. Prior frame-level visual notes may exist, so use a reviewer who has not seen the threshold decisions. Give the reviewer only anonymous case IDs and images. Keep the answer key and scene notes private until review is locked.

Use `worth_retaining` for apparent shared travel space or a plausible crossing path, `not_needed` for clearly unrelated or separated traffic, and `uncertain` when a single frame, occlusion, or ambiguous targets prevent assessment. Record an explicit reason. This pilot evaluates frame-level relevance to a review queue. Report counts by threshold group and retain uncertainty as a distinct outcome.

```powershell
python blind_review.py freeze --queue runs\distance-v2\review.csv --out runs\distance-v2\blind-v1
python blind_review.py summarize --key runs\distance-v2\blind-v1\answer_key.csv --decisions runs\distance-v2\blind-v1\blind_review.csv --out runs\distance-v2\blind-v1\summary.csv
```

Pilot outcome from one reviewer using six camera views of a single keyframe per case:

| 10 m rule | Worth retaining | Not needed |
| --- | ---: | ---: |
| Retained | 4 | 1 |
| Removed | 0 | 4 |

The one retained frame marked not needed was R02, `scene-0271` (9.73 m). The reviewer reported that the pedestrian was on the sidewalk to the car's right and the car was in the vehicle lane. In the reviewer's judgment, their paths did not intersect. This case motivates checking shared travel space in addition to distance. Other cases have decisions without individual reasons. The pilot covers a small sample selected from frames with local images. The counts describe that sample.

Choose a fresh output directory for each run. The source flag records the operator's input designation in `run.json`.

The synthetic fixture has two scenes, four keyframes, and five annotations. Both rules should match `s1/k1` only. In `s2` a car and pedestrian appear in different keyframes, and the pedestrian has visibility bin `4`. The second keyframe in `s1` has a pedestrian with missing visibility. These cases exercise same-frame joins, scene aggregation, and the visibility filter.

## Outputs and review

| File | Meaning |
| --- | --- |
| evidence.csv | Rule and keyframe with the contributing source annotation tokens |
| scene_hits.csv | Derived candidate labels, one row per rule and matching scene |
| stats.csv | Run denominators and rule hit counts |
| review.csv | Earliest evidence keyframe for each matching rule and scene, initially pending |

For each selected row, open the source scene and keyframe. Inspect the annotations and, where available, the synchronized camera images. Record the reviewed rule, whether the evidence supports it, and a short reason. Preserve source tokens and record the reviewer. The queue takes the first hit per scene for practical inspection. To estimate precision from a broader evaluation, define and document a sampling design. Recall requires reviewing rule misses too.

Copy the review file before editing. Leave unreviewed rows as `pending`. Use `confirmed`, `rejected`, or `uncertain` for reviewed rows. Provide a reviewer and notes for each decision. Export decisions as an action queue:

```powershell
.\.venv\Scripts\python.exe feedback.py runs\mini\review-edited.csv runs\mini\feedback.csv
```

Group rejected cases by reason before changing a rule and retain the original candidates for comparison. Document any revised threshold in a new rule version. Report source counts, candidate hit counts, review decisions, and evaluation metrics separately. Synthetic outputs exercise the pipeline.

#### Blinded crossing-distance results

A reviewer assessed all 12 frames before the map strata were disclosed. Among six frames within 10 m of a mapped crossing, the reviewer marked two worth retaining, three not needed, and one uncertain. Among six farther frames, two were worth retaining and four not needed. The strict crossing filter would remove M01 (35.42 m) and M06 (43.13 m), both marked worth retaining. M01 was outside the mapped drivable polygon and M06 was inside. The labels reflect relevance as judged from six camera views of one keyframe. This stratified review describes the selected cases. Keep crossing proximity as contextual evidence and retain far cases for review.

#### Box projection for annotation quality review

Pass `--corners` to `project_centers.py` to export the eight projected corners of each official 3D box in the selected views. Corners are indexed by the signs of the local length, width, and height axes. Two corners form an edge when their indices differ by one bit. The export covers boxes with all eight corners in front of the camera and at least one projected corner within the image.

In M08 and M10, the pedestrian box overlaps the selected car box in the image. The pedestrian center is about 5.9 m farther in camera depth in both cases. This supplies a plausible occlusion explanation. The frames remain flagged for source-label review.

Follow-up with nearby keyframes tracked the same annotated pedestrian instance. M08 shows a clearly visible person in the projected region before and after the anchor. The sign and car obscure the anchor region. M10 remains unresolved because the projected area contains distant detail and is intermittently occluded by vehicles. The original interaction review decisions are preserved.

After reviewing the nearby frames, the reviewer confirmed pedestrian presence in both cases and judged that the pedestrian paths did not overlap the vehicle paths. Both remain excluded from the interaction review set. The exact projected pedestrian identity in M10 remains unresolved.

### Fixed-budget ranking experiment

Rank the V2 population by anchor distance or by the minimum paired distance over the next observed keyframe interval using linear interpolation. The motion rank falls back to anchor distance when either track is absent at the next contiguous keyframe. This offline heuristic measures proximity over time. It does not use map membership as a hard filter.

```powershell
python rank_review.py --metadata data\v1.0-trainval --pairs runs\distance-v2\pairs.csv --exclude runs\trainval\review_trainval_all_parts.csv runs\distance-v2\review.csv runs\map-experiment\review_key.csv --out runs\ranking-v1
```

The run had 17,063 eligible keyframes after exclusions. Each rank selected 20 different scenes. The lists shared 19 exact keyframes, for 21 unique frames. A shared frame receives one blinded decision that is counted on both lists. Report worthwhile and uncertain cases at the fixed budget. With only one exclusive frame per list, this pilot can reveal a difference on those cases, but it has limited ability to distinguish the ranking methods.

One blinded reviewer completed all 21 unique frames. The distance ranking returned 10 worthwhile frames out of 20, and the short-term motion ranking returned 11 out of 20. The other 10 and 9 frames, respectively, were marked not needed. Both lists selected the same 20 scenes and differed only in the selected frame for scene-0202 at rank 16. The distance frame was marked not needed because the paths did not overlap. The motion frame was marked worth retaining because a rear pedestrian could be relevant if the vehicle reversed. This is a conditional review finding from one differing case, not evidence of a general ranking improvement.

### Paired disagreement review

Pass `--disagreements 6` to sample six scenes where the distance and motion rankings choose different keyframes. Add the previous ranking key to the exclusion inputs so that its scenes stay out of this pilot. The reported run had 16,326 eligible keyframes and 175 scenes with differing winners. Compare the two frames from each sampled scene without disclosing their ranking source. Record A, B, both useful, neither useful, or uncertain along with a reason. This conditions on disagreements and measures reviewer preference within the selected scene pairs. It does not estimate a top-20 yield.

The six-pair review produced four neither-useful outcomes and one both-useful outcome. The remaining pair, D05, favored the motion-selected frame only under a hypothetical reversing maneuver. The reviewer would keep neither frame if the vehicle were moving forward. Neither ranking had an unconditional win in this pilot. The review suggests recording maneuver assumptions separately from observed interactions.

### Quality gate and cross-platform verification

After generating the label catalog and recording the paired-review results, run:

```text
python audit_experiment.py --baseline runs/trainval/evidence.csv --pairs runs/distance-v2/pairs.csv --stats runs/distance-v2/stats.csv --catalog runs/distance-v2/label_catalog.sqlite --paired-review runs/ranking-disagreement-v1/completed_results.csv --out runs/experiment_quality.json
```

The paired-review input is the frozen ranking key joined to the recorded decisions and reasons, with the anonymous pair ID and side attached. The audit checks keyframe uniqueness, source-object references, strict distance thresholds, Spark/SQLite summary agreement, SQLite integrity, and review lineage. Windows and Ubuntu under WSL both reproduced the same report for 27,108 baseline keyframes, four rule summaries, and six paired reviews.

## CenterPoint detection feedback experiment

The evaluation manifest uses the official 150-scene nuScenes validation split. It contains 6,019 keyframes, including 2,932 frames with a low-visibility pedestrian and 2,869 frames with a pedestrian–car pair under 10 m. These overlapping flags describe frame-level slices. Report pedestrian detection results for each slice separately, and keep official full-validation metrics distinct.

The OpenPCDet CenterPoint dataset configuration uses ten LiDAR frames per inference example, including the current keyframe and up to nine previous sweeps. The validation manifest requires 58,066 unique LiDAR files: 6,019 keyframes and 52,047 historical sweeps. Check the inventory before running GPU inference. Keyframe packs supply current scans; historical scans require the Trainval LiDAR archives.

```bash
python prepare_detection_eval.py --metadata data/v1.0-trainval --official-splits data/official_nuscenes_splits.py --pairs runs/distance-v2/pairs.csv --evidence runs/trainval/evidence.csv --dataroot data --out runs/centerpoint-design
```

Use the official nuScenes devkit splits.py as the split input. The script reads its validation list without executing the downloaded source. The training pilot selects the same 100 eligible training scenes for both arms, one frame per scene. The control uses a deterministic random-like frame selection; the targeted arm selects a frame showing a low-visibility pedestrian. The two arms share 61 frames, a fact to report when interpreting the pilot. Keep model initialization, training steps, augmentations, and the independent validation set fixed. No model training or accuracy measurement is included in this preparation run.

### Measured results on the 132-frame slice

The GPU runs used the [MMDetection3D CenterPoint 0.075 m checkpoint and matching circular NMS configuration](https://github.com/open-mmlab/mmdetection3d/tree/v1.4.0/configs/centerpoint). The fixed validation slice has one frame from each of 132 official validation scenes, excluding scenes used in two earlier smoke tests. It contains 581 eligible pedestrian boxes, including 120 in official visibility level 1 (0–40%) and 75 in that level with 1–4 LiDAR points in the annotated keyframe box.

Each training arm used 100 frames from the same 100 official training scenes, one frame per scene, and 100 AdamW updates from the same checkpoint. The run used batch size 1, learning rate 0.00001, weight decay 0.01 and gradient clipping at 10. The portable training subset omits adjacent annotations for velocity targets, so velocity regression was disabled. Each seed changes the order of training scenes for both arms. The distance-and-point-count arm selected low-visibility targets across the 20 m distance and 4-point boundaries. Its final allocation was 22 near sparse, 23 near denser, 28 far sparse, 17 far denser and 10 same-scene fallback frames. It shared 14 frames with the random arm.

The evaluator filters both predictions and annotations to an ego range under 40 m and excludes annotations with zero LiDAR and radar points. It matches predictions in descending score order to the closest eligible unmatched annotation in the same frame, using a ground-plane center distance under 2 m. The table uses a fixed score threshold of 0.30 and reports slice-level pedestrian metrics.

| Training order | Arm | Lowest visibility | Lowest visibility, 1–4 points | Overall recall | Precision | False positives |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| — | Pretrained | 99/120 | — | 91.6% | 69.5% | 233 |
| Scene-token order | Random | 99/120 | — | 91.7% | 73.9% | 188 |
| Scene-token order | Visibility rule | 99/120 | — | 92.1% | 73.6% | 192 |
| 17 | Random | 100/120 | 57/75 | 92.3% | 73.2% | 196 |
| 17 | Visibility rule | 99/120 | 56/75 | 92.1% | 73.1% | 197 |
| 17 | Distance and point count | 100/120 | 57/75 | 92.4% | 71.8% | 211 |
| 73 | Random | 99/120 | 56/75 | 91.7% | 74.2% | 185 |
| 73 | Visibility rule | 98/120 | 55/75 | 91.4% | 74.1% | 186 |
| 73 | Distance and point count | 100/120 | 57/75 | 92.1% | 73.2% | 196 |

| Training order | Matched false positives | Random, sparse low visibility | Distance and point count, sparse low visibility |
| --- | ---: | ---: | ---: |
| 17 | 196 | 57/75 | 56/75 |
| 73 | 185 | 56/75 | 55/75 |

The matched-false-positive analysis sweeps score thresholds on the same validation slice and uses the random arm's false-positive count at 0.30 as the budget. It is a post-hoc comparison. The distance-and-point-count arm showed no recall gain at matched false-positive counts in these two runs.

### Error review and feedback

Align detections by sample and annotation token. Of the 20 lowest-visibility annotations missed across the original checkpoint and six random or visibility-rule runs, 19 had 0–4 LiDAR points in the keyframe annotation box. Two cases that differed between arms had boxes within 0.30 m of the annotation in both runs, with confidence scores just above or below 0.30. Image confirmation remains pending for those two cases. The earlier smoke-test review recorded two occluded pedestrians, two seated pedestrians, and one annotation pending cross-frame visual confirmation. Review observations are stored separately from the official annotations used for scoring.

### Reproduce training and evaluation

The tested environment used Linux, Python 3.8, PyTorch 2.0.0 with CUDA 11.8, MMDetection3D 1.4.0, MMCV 2.1.0, MMDetection 3.3.0, MMEngine 0.10.7 and spconv-cu118 2.3.6. Obtain nuScenes through its official distribution. The commands below take locally prepared bundles as inputs. The preparation command above creates the official validation population and original training-arm manifests. The exact 132-frame subset, part membership inventory and final stratified manifest were generated separately for the measured runs.

- Each bundle contains the selected files under `samples/LIDAR_TOP` and `sweeps/LIDAR_TOP` along with `metadata_subset/{sample_data,ego_pose,calibrated_sensor,sample_annotation,instance,category}.json`.
- The validation bundle contains `manifest.csv` with `scene_name,sample_token,scan_offset,filename`. Offset 0 identifies the keyframe. Each selected validation keyframe has nine linked historical scans.
- Each training bundle contains `training_arms.csv` with `arm,scene_token,sample_token` and `lidar_manifest.csv` with `sample_token,scan_offset,filename`. Follow the official `sample_data.prev` chain for up to nine sweeps. Include the available scans when the chain ends early.
- The evaluation ZIP contains the validation manifest and metadata tables at its root. The evaluator reads these tables and the prediction JSONL.

```bash
CFG=/path/to/mmdetection3d/configs/centerpoint/centerpoint_voxel0075_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py
CKPT=/path/to/centerpoint_mmdet3d_04cb3a3b.pth
mkdir -p runs/centerpoint
python centerpoint_mmdet3d_smoke.py --data data/validation132 --config "$CFG" --checkpoint "$CKPT" --out runs/centerpoint/baseline.jsonl
for seed in 17 73; do
  for arm in random_frame low_visibility_frame stratified_frame; do
    TRAIN=data/original_arms
    if [ "$arm" = stratified_frame ]; then TRAIN=data/stratified_arm; fi
    OUT="runs/centerpoint/${arm}_${seed}"
    python finetune_centerpoint_pilot.py --data "$TRAIN" --config "$CFG" --checkpoint "$CKPT" --arm "$arm" --frames-per-arm 100 --shuffle-seed "$seed" --out "$OUT.pth"
    python centerpoint_mmdet3d_smoke.py --data data/validation132 --config "$CFG" --checkpoint "$OUT.pth" --out "$OUT.jsonl"
  done
done
for predictions in runs/centerpoint/*.jsonl; do
  python evaluate_pedestrian_smoke.py --bundle data/evaluation_metadata.zip --predictions "$predictions" --out "${predictions%.jsonl}"
done
```

Omit `--shuffle-seed` to reproduce the original scene-token training order. For a matched-false-positive comparison, score ordered predictions incrementally with the same one-to-one matching policy and use the lowest threshold whose false-positive count stays within the paired random-arm budget.
