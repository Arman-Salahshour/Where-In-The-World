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
- B: explainability of predictions (`src/g07/explain.py`, `src/g07/cues.py`, notebook 04)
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
