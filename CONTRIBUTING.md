# Contributing

```bash
make setup    # install the pinned packages (Python 3.11)
make lint     # ruff check and ruff format --check
make test     # pytest, needs 80% coverage
make repro    # the whole pipeline on drawn frames with the mock model, no key needed
```

CI runs the same three checks. The mock never looks at an image, so `make repro` shows that the code runs, not how
good a model is. Its output stays in `out/`, which git ignores.

## Measure a real model

1. Put nuScenes-mini in `data/nuscenes/` (`v1.0-mini/` and `samples/CAM_FRONT/`). The licence does not allow
   sharing the images, so never commit them.
2. `python scripts/make_reference_labels.py` writes the labels from nuScenes' annotations.
3. Run each prompt with `FRAME_SOURCE=nuscenes VLM_BACKEND=openai`, a `VLM_BASE_URL` and a `VLM_MODEL`:
   `python scripts/run_inference.py --prompt-version v2 --max-frames 404 --no-dedup`
4. Copy `out/runs/<prompt>/` to `results/runs/<run>/<prompt>/` and run `python scripts/evaluate_real.py`.

## Rules

- **Change a prompt by adding a file** (`prompts/v4.yaml`), so older results keep their meaning. Fill in every key and
  say in `changelog` what changed and why.
- **`src/vsm/taxonomy.py` defines the classes.** A new class also needs a motif in `datasets.py`, evidence text for the
  mock in `vlm.py`, and a rule in `nuscenes_data.py` if nuScenes annotates it.
- **Tests stay offline.** Use `ImageEmbedder(pretrained=False)` and `MockVLM(..., sleep=False)`.
- **No number in the README without a file in `results/`.**
