# g07-p3: Where in the World?

IN5310 final project, group 07. Probabilistic and explainable visual geolocation on OpenStreetView-5M.

## Run

```bash
make          # sets up .venv, runs the tests and the contract demo, writes output/
make test     # tests only
make lint     # ruff check and format check
make format   # auto-fix with ruff
make docker   # the same inside the pytorch/pytorch image
make clean    # remove .venv and everything generated in output/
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
| `milestones/`       | one short README per milestone                                           |
| `report` branch     | LaTeX source of the report                                               |

## Components

- A: probabilistic location prediction (flow matching on the sphere)
- B: explainability of predictions
- C: robustness to textual cues

All three read the same stored embeddings and write the same result format, see `src/interfaces.py`.
