# VlmScenarioMiner

Finds driving scenes worth a second look, such as roadworks or a half-hidden pedestrian, by asking a vision-language
model about each camera frame. Answers are checked against a JSON schema, cached, scored, and saved as a Parquet table
that you can query by scenario.

Measured with Qwen2.5-VL 7B and 3B on one NVIDIA A40, vLLM 0.10.0, Python 3.11. The tests need no GPU and no key.

## Results on real frames

All 404 front-camera frames of [nuScenes-mini](https://www.nuscenes.org/nuscenes) (10 drives), three prompts:

- **v1** only names the classes.
- **v2** adds definitions, examples and rules for the confidence value.
- **v3** adds worked examples and a self-check.

The reference is nuScenes' own human annotation: cones, barriers, construction vehicles and workers count as roadworks.
Frames where the evidence is far away or tiny are left out, 69 for roadworks and 142 for pedestrians.

**Roadworks** (87 frames with, 248 without)

| Model | Prompt | Precision | Recall | F1 [95% interval] | Evidence copied from the prompt |
|---|---|---:|---:|---|---:|
| 7B | v1 | 0.36 | 0.77 | 0.49 [0.08, 0.80] | 0 of 220 |
| 7B | v2 | 0.96 | 0.51 | 0.66 [0.11, 0.82] | 40 of 47 |
| 7B | v3 | 0.96 | 0.54 | 0.69 [0.10, 0.87] | 12 of 49 |
| 7B, uncropped image | v2 | 0.98 | 0.56 | 0.72 [0.11, 0.90] | 37 of 56 |
| 3B | v1 | 0.48 | 0.86 | 0.62 [0.17, 0.86] | 0 of 197 |
| 3B | v2 | 0.30 | 0.99 | 0.46 [0.13, 0.75] | 346 of 346 |
| 3B | v3 | 0.54 | 0.87 | 0.66 [0.22, 0.88] | 161 of 166 |

**Partly hidden pedestrians** (34 frames with): 7B found 11 with v1, 1 with v2 and none with v3. 3B never found one.

What this shows:

- **No prompt is a proven winner.** With ten drives the intervals are very wide, and the 7B gain from v1 to v3 (+0.20 F1)
  could be chance [-0.11, +0.49].
- **On 7B, the longer prompts trade recall for precision.** They stop calling building sites and scaffolding roadworks,
  but miss about half of the real roadworks and nearly all hidden pedestrians.
- **The "evidence" text is not evidence.** With v2, every reason the 3B model gave for roadworks was an example sentence
  copied from the prompt, and 201 of those labels were wrong.

An emergency vehicle never appears in these ten drives, and nuScenes does not annotate changed road layouts, so those two
classes are not scored here.

## Checked against my own labels

I also labelled 100 of the 404 frames by hand, about ten from each drive, on a page that hides what the models and nuScenes said. I marked
roadworks in 13 frames, a changed road layout in 20, a partly hidden pedestrian in 6 and nothing in 65.

| Model | Prompt | Roadworks found | False alarms | Roadworks F1 [95% interval] | Road changes found | False alarms |
|---|---|---:|---:|---|---:|---:|
| 7B | v1 | 13 of 13 | 43 | 0.38 [0.09, 0.62] | 1 of 20 | 0 |
| 7B | v2 | 9 of 13 | 4 | 0.69 [0.29, 0.80] | 0 of 20 | 0 |
| 7B | v3 | 9 of 13 | 3 | 0.72 [0.33, 0.86] | 0 of 20 | 0 |
| 7B, uncropped image | v2 | 9 of 13 | 7 | 0.62 [0.15, 0.77] | 0 of 20 | 0 |
| 3B | v1 | 13 of 13 | 37 | 0.41 [0.12, 0.61] | 13 of 20 | 35 |
| 3B | v2 | 13 of 13 | 77 | 0.25 [0.06, 0.45] | 0 of 20 | 0 |
| 3B | v3 | 13 of 13 | 26 | 0.50 [0.17, 0.69] | 2 of 20 | 10 |

- **The dataset's annotations are a loose reference.** Of the 23 frames nuScenes clearly counts as roadworks, I marked 10. It counts every
  cone, even one on the pavement. My rule was work on or beside the lane.
- **The longer 7B prompts still look better on roadworks**, mostly through fewer false alarms: 43 with v1, 3 with v3.
  The gain (+0.34 F1) could still be chance [-0.06, +0.66].
- **No run found any of my 6 hidden pedestrians**, and only 3B with v1 found many road changes, with 35 false alarms.

## Speed and cost

**Valid JSON:** the first answer fitted the schema on every frame, except for 3 of 404 with 7B v1 and 60 of 404 with 3B
v2. Asking once more fixed all but 2 and 14 of them.

**Speed:** 7B handled 1.6 to 1.8 frames per second with 24 parallel requests, about $0.04 for all 404 frames at $0.59
per GPU hour. 3B handled 2.1 to 2.9. One request at a time took 3.4 seconds per frame (median of 40 frames).

**Skipping near-duplicates** saves calls but can drop a frame whose label differs from the one kept. At a similarity
threshold of 0.99 it skips 10 of 404 frames, one with different labels. At 0.95 it skips 96, 12 with different labels.

Files: [summary](results/summary.json), [answers](results/runs), [reference labels](results/reference_labels.jsonl),
[my labels](results/hand_labels.jsonl), [duplicates](results/dedup.json).

## How it works

```
frame -> crop to the road -> skip near-duplicates -> prompt vN -> model -> check JSON, ask again once -> cache
      -> predictions.jsonl -> scores
                           -> Parquet, one folder per class -> DuckDB
```

An answer from 7B with v3 (`bbox_hint` is the model's guess and is never checked):

```json
{"frame_id": "9813c23a5f1448b09bb7910fea9baf20",
 "labels": [{"class_name": "construction_zone", "confidence": 0.85, "bbox_hint": [648, 200, 716, 245],
             "evidence": "orange and white barriers blocking the right lane"}],
 "notes": "barriers clearly block the right lane, indicating ongoing construction"}
```

A run stops with an error if more than 20% of the answers cannot be read.

## Run it

```bash
make setup                         # Python 3.11
make test                          # offline
make repro                         # the whole pipeline on drawn frames with a mock model
python scripts/query.py --tag construction_zone --min-conf 0.6
```

The mock never looks at an image. It only shows that the code runs.

To repeat the results, put nuScenes-mini in `data/nuscenes/` and run `scripts/run_real_models.sh` on a machine with a
24 GB NVIDIA GPU and vLLM. For any other OpenAI-compatible server, set `VLM_BACKEND=openai`, `VLM_BASE_URL`, `VLM_MODEL`
and `OPENAI_API_KEY`. The nuScenes licence does not allow sharing its images, so none are in this repository.

## Limitations

- The labels for all 404 frames come from object annotations. nuScenes does not mark fences or scaffolding, so some "false
  alarms" show a real building site, and a single cone on the pavement counts as roadworks.
- My own labels cover 100 frames, and only I made them. Nobody checked them, and hidden pedestrians are easy to miss.
- Ten drives in two cities, one camera, daylight and night mixed. The scores do not carry over to other data.
- Only two open models were tested, each frame once.

## What I learned

- My first real run looked finished and was worthless. vLLM's prefix caching with parallel requests made the 7B model
  answer garbage on the two longer prompts, and my pipeline counted that as "no scenario found". One request at a time
  worked, and so did turning the cache off. Now a run like that fails.
- My old F1 gain from 0.59 to 0.90 came from a mock with a lower error rate built in for each newer prompt. It measured
  nothing. On real frames the prompts differ far less, and in both directions.
- Examples in a prompt leak into the answers. I only noticed because the same barrier was "seen" in 307 frames.
- 404 frames from ten drives are closer to ten samples than to 404. Resampling whole drives made that visible.
- The reference matters as much as the model. My labels and the dataset's disagreed on more than half of its roadworks frames.
