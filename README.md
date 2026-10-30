# g07-p3: Where in the World?

IN5310 final project, group 07. Probabilistic and explainable visual geolocation on OpenStreetView-5M.

## Run

```bash
make          # sets up .venv; lint, tests, tiny sample, embeddings, baselines, results table + world map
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

`make` builds a tiny seeded sample and embeds it; both steps are skipped when their output exists.

```bash
 # 100 / 25 / 25 images, seed 42, shard 00
make data      
# -B forces a rebuild with another size                                   
make -B data N_TRAIN=4000 N_VAL=1000 N_TEST=1000   
# GPU node recommended, CPU works for the tiny sample
make embeddings
```

- `src/data.py` reads only what the sample needs from the Hub: the index of the image zip, the
  sampled images, and the CSV rows of that shard (streamed, cached in `input/osv5m/`). Zips or
  CSVs already in `input/osv5m/` are used instead, so for large samples download the zips first
  (`data.download_images`). `INPUT_DIR` moves the data folder.
- train/val are split by Mapillary `sequence` (no near-duplicates across them), test comes from
  the official test set. Same seed and shards give the same sample.
- Output: `input/osv5m/images/sample/{train,val,test}/<id>.jpg`, `.../sample/splits.parquet`
  (all metadata), and `output/embeddings/geoclip.npz`, an `EmbeddingSet` with all three splits,
  plus `geoclip.json` (encoder, preprocessing, runtime per image).

```python
import constants as C
import interfaces as I
from data import load_splits, make_loader
from encoder import load_geo_encoder

emb = I.EmbeddingSet.load(C.EMBEDDINGS_PATH)
# ids, embeddings, lat, lon, country
train = emb.select("train")
# extra labels: sequence, drive_side, ...
meta = load_splits().set_index("id").loc[train.ids]
# (images (B, 3, 224, 224) in [0, 1], ids)
loader = make_loader(load_splits(), "test")
# frozen; CLIP normalization is inside
encoder = load_geo_encoder()
```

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

It builds data, embeddings, and the head first if they are missing. The first run downloads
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
make explain-ids EXPLAIN_EMBEDDINGS=/fp/projects01/ec674/g07_shared/geoclip_500k/geoclip.npz
# A5: maps of grad, SmoothGrad, IG, Shapley + deletion/insertion (dry run first: --n-images 64)
python scripts/run_faithfulness.py
# A6: mean-map and class sanity checks, on the A5 maps
python scripts/run_sanity.py
# A7: DINO boxes + stuff segmentation, cue shares and cue deletion
python scripts/run_cues.py
```

Results go to `output/explain/{faithfulness,sanity,cues}/`. Notebooks 07-09 read them,
notebook 10 is the A8 annotation (100 images) and the agreement with the maps.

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
from PIL import Image

import g07.constants as C
from g07.explain.cues import detect_cues, load_dino

processor, dino = load_dino()
meta = load_splits().set_index("id")
img = Image.open(C.OSV5M / meta.loc[ids[0], "image_path"]).convert("RGB")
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
