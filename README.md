# g07-p3: Where in the World?

IN5310 final project, group 07. Probabilistic and explainable visual geolocation on OpenStreetView-5M.

## Run

```bash
make          # sets up .venv; lint and tests
make test     # tests only
make lint     # ruff check and format check
make format   # auto-fix with ruff
make docker   # the same inside the pytorch/pytorch image
make clean    # remove .venv and everything generated in output/
make explain  # B: saliency, deletion/insertion curves and DINO cue boxes (GPU recommended)
make faithfulness sanity cues  # B on the explainability subset (GPU, see Explainability)
```

No prompts, no manual setup. `input/` and `output/` are filled by `make` and are not committed.

## Layout

| Path                | What                                                                     |
| ------------------- | ------------------------------------------------------------------------ |
| `src/`              | all source code                                                          |
| `src/interfaces.py` | the contract between components: embeddings, predictions, boxes, results |
| `tests/`            | unit tests, run by `make test` and in CI                                 |
| `input/`            | data, downloaded by the Makefile                                         |
| `output/`           | everything the code generates, uploaded as a CI artifact                 |
| `notebooks/`        | EDA and step-by-step versions of the pipeline (`ruff` checks them too)   |
| `milestones/`       | one short README per milestone                                           |
| `report` branch     | LaTeX source of the report                                               |

## Components

- A: probabilistic location prediction (flow matching on the sphere)
- B: explainability of predictions (`src/g07/explain/`, notebooks 04-10)
- C: robustness to textual cues

All three read the same stored embeddings and write the same result format, see `src/interfaces.py`.

## Data and embeddings

The embeddings of all OSV-5M images are made once on Fox, in two steps. After that every component only loads them.

```bash
# 1. Embed: one task per image shard (98 train + 5 test, ~50k images each), ~10 min on one GPU each
sbatch --array=0-102%10 scripts/data/embed_shards.sbatch
# 2. Splits: once all 103 shards exist (CPU job, reads train.csv, downloads the test zips)
python scripts/data/make_splits.py
```

On Fox: `module load Python/3.11.5-GCCcore-13.2.0`, and set `INPUT_DIR` and `OUTPUT_DIR`
(`/fp/projects01/ec674/jannikr/large/{input,output}`). `make` does not build the data, it only checks
that `output/embeddings/splits.parquet` exists.

**How it works**

- `embed_shards.py` downloads one image zip, embeds every image with the frozen GeoCLIP encoder
  (512-d, float16) and deletes the zip again, so storage stays small. Result:
  `output/embeddings/shards/<split>_<NN>.npz` with `ids` and `embeddings`. Finished shards are skipped.
- `make_splits.py` decides the splits afterwards, from the metadata only, and writes
  `output/embeddings/splits.parquet` (`id`, `split`, `rank`, `latitude`, `longitude`, `country`,
  `sequence`, and `image_path` for test images):
  - **test**: the official OSV-5M test set (210,122 images).
  - **val**: 20,000 random images of the train pool, each from a different Mapillary
  - **train**: the rest of the train pool, without the other images of the val sequences and everything closer than 1 km to a val image (about 427k removed in total). 4,447,130 images.
  - `rank` is a seeded shuffle inside each split. `rank < N` is the first N images, and a smaller
    train set is always contained in a larger one (`C.TRAIN_SIZES`, data scaling study).
- Only test images are kept as images, as `input/osv5m/images/test/NN.zip` (`image_path` is
  `images/test/NN.zip::member`, read without extracting). Train and val exist as embeddings only.
- Fair comparison: all models are scored on the same first `C.N_EVAL` (2,000) val and test images.

```python
import g07.constants as C
from g07.data.embeddings import load_embedding_set
from g07.data.encoder import load_geo_encoder
from g07.data.osv5m import load_splits, make_loader, read_image

# the first N images of each split (None = all); only these rows are read into memory
data = load_embedding_set(100_000, n_val=C.N_EVAL, n_test=C.N_EVAL)
# ids, embeddings, lat, lon, country
train = data.select("train")
# extra labels: sequence, rank, ...
meta = load_splits().set_index("id").loc[train.ids]
# test images only: (images (B, 3, 224, 224) in [0, 1], ids)
loader = make_loader(load_splits(), "test")
# one test image as a PIL image
image = read_image(load_splits().query("split == 'test'").image_path.iloc[0])
# frozen; CLIP normalization is inside
encoder = load_geo_encoder()
```

`load_embedding_set` raises an error if a requested embedding is missing, so a broken split never
passes silently.

Images are never normalized outside `GeoEncoder`, so attribution works on plain pixels:
`x.requires_grad_(True)`, then `encoder(x)` and backprop to `x`.

## Explainability

Here, we try to answer three things for a prediction: where in the image the model looks (saliency
heatmap), whether we can trust that heatmap (deletion/insertion curves vs. a random ordering),
and what is actually in the image (signs, poles, vegetation... boxes from Grounding DINO).

The model we explain is the frozen GeoCLIP encoder + the head of the countries predictor; So first we need the head
through using (`make baselines`). Everything is in `src/g07/explain/`:

- `model.py`: the model wrapper; `attribution.py`: grad, SmoothGrad, Integrated Gradients, Shapley
- `faithfulness.py`: deletion/insertion and the A5 evaluation; `sanity.py`: A6 checks
- `cues.py`: Grounding DINO cue boxes (J1 box format) and SegFormer stuff labels;
  `cue_analysis.py`: A7 cue shares and cue deletion; `annotate.py`: A8 human cues
- `subset.py`: the fixed explainability subset (A3); `plots.py`, `pipeline.py`: B1 figures and `run_pipeline`

`import g07.explain as E` gives all the functions.

`notebooks/04_explain.ipynb` builds the same thing step by step, with the reasoning behind each
step. Read that if you want to know why something is done the way it is.

### Running it

```bash
# 5 seeded test images, GPU recommended
make explain
# more images
make explain N_EXPLAIN=50
# other options: --help
python scripts/run_explain.py --method grad_x_input --no-dino
```

It needs the splits (see Data and embeddings) and builds the head first if it is missing. The first run downloads
Grounding DINO (~700 MB), so set `HF_HOME` somewhere with space on your work space.

Output in `output/explain/`:

- `figures/<id>.png`: heatmap + deletion and insertion curves for each image
- `figures/<id>_cues.png`: the DINO boxes on the original image
- `auc.csv`: one row per image, AUCs for the heatmap and for the random ordering
- `results.json`: mean AUCs as J1 result rows, `boxes.json`: the cue boxes (J1)

How to read the AUCs: deletion should be **lower** than random, insertion **higher**. If not,
the heatmap is not telling us much about the model.

### On the explainability subset (A3-A8)

A fixed, seeded subset of 900 test images (half correct, half wrong), every method on every
image. GPU jobs on Fox: activate the venv, then `sbatch scripts/explain_job.sh <script> [options]`.

```bash
# A3: the subset; rerun whenever the head is retrained
make explain-ids
# A5: maps of grad, SmoothGrad, IG, Shapley + deletion/insertion (dry run first: --n-images 64)
python scripts/run_faithfulness.py
# A6: mean-map and class sanity checks, on the A5 maps
python scripts/run_sanity.py
# A7: DINO boxes + stuff segmentation, cue shares and cue deletion
python scripts/run_cues.py
```

Results go to `output/explain/{faithfulness,sanity,cues}/`. Notebooks 07-09 read them,
notebook 10 is the A8 annotation (100 images) and the agreement with the maps.

### The flow model (A)

The same pipeline explains the flow (`src/g07/explain/flow.py`): the target is the predicted
location and the score is log p(location | image), the flow's density computed with a
differentiable ODE. A prediction counts as correct within 750 km. Add `--model flow` to every
script above; results go to `output/explain_flow/`. The model is the flow trained on all train
images (`notebooks/location/flow_matching_full.ipynb`, saved in `g07_shared/flow_matching_full/`).
Every notebook 04-10 has a "Flow model (A)" part at the end.

### Using it from Python

```python
from g07.data.osv5m import load_splits, make_loader
from g07.explain import deletion_insertion, load_classifier, random_baseline, saliency

# frozen GeoCLIP + country head, eval mode
model = load_classifier()
# small batches, the backward pass through ViT-L needs a lot of memory
images, ids = next(iter(make_loader(load_splits(), "test", batch_size=8)))

# heatmaps (8, 224, 224) with raw values, targets = predicted class per image
heatmaps, targets = saliency(model, images, method="grad")

res = deletion_insertion(model, images[0], heatmaps[0], targets[0])
rand = random_baseline(model, images[0], targets[0])
print(res["auc_del"], rand["auc_del"], res["auc_ins"], rand["auc_ins"])
```

Cue boxes for one image:

```python
   from g07.data.osv5m import load_splits, read_image
   from g07.explain.cues import detect_cues, load_dino

   processor, dino = load_dino()
   meta = load_splits().set_index("id")
   img = read_image(meta.loc[ids[0], "image_path"]).convert("RGB")
   boxes = detect_cues(img, ids[0], processor, dino)  # J1 ImageBoxes
```

### Things to know

- `saliency` takes the gradient of the **logit**, not the probability. By default it explains
  the predicted class; pass `targets=` to ask about another country.
- Heatmaps come back raw. Only `plot_gradients` normalizes them (99th percentile).
- Deletion/insertion removes whole 14×14 patches (the ViT tokens), 8 per step. Removed patches
  become black, insertion starts from a blurred copy of the image.
- DINO runs on the **original** image, not the 224 crop, so boxes are in original pixels like
  the OCR boxes from C. To use them on the heatmap you have to map them to the crop first.
- A detection is only kept if DINO's phrase contains a whole prompt phrase. "road marking"
  often comes back as just "road" (and boxes the whole road), so those are dropped. Prompt
  and label mapping are at the top of `cues.py` if you want to change them.
- `tests/explain/test_explain.py` runs the whole pipeline on 5 images with a fake model, so you can
  change things without a GPU and still check that nothing broke.
