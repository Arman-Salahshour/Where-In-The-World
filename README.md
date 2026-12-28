# Where in the World?

Given a street-view photo, where on Earth was it taken? Many photos fit several places, so our model returns a probability density over the globe instead of one point. It is a Riemannian flow matching model on the sphere, trained on 4 million images from [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m).

My part was finding out what the model looks at. A flow has no class score for the usual attribution methods to explain, so I made its log density differentiable back to the pixels, explained that, and tested whether the resulting heatmaps can be trusted.

![Shapley maps on four photos, with the error of each guess](assets/shapley_maps.jpg)
*Shapley maps for the model's guess (red supports it). The last two panels are the same photo: one added line of Swedish text moves the guess from the western United States to Norway.*

## Results

**The model.** Best GeoScore of the five models we trained (3422 of 5000), with a median error of 286 km on 20,000 test images. A von Mises-Fisher mixture has a similar median (281 km) and better likelihood, but more large misses.

**Which heatmaps can be trusted.** I compared four methods on 900 test images, half guessed correctly and half wrongly.

| Method | Deletion ↓ | Insertion ↑ | Same map for a different location? ↓ |
| --- | --- | --- | --- |
| Gradient | -0.08 | -0.43 | 0.83 |
| SmoothGrad | -1.21 | +0.88 | 0.81 |
| Integrated Gradients | -1.23 | +1.08 | 0.09 |
| **Shapley values** | **-3.69** | **+3.05** | **0.04** |

*Deletion and insertion: area under the log-density curve, in nats, relative to removing or restoring patches in random order. Last column: rank correlation between the maps for two locations at least 2,000 km apart (431 images).*

- Plain gradients rank patches no better than chance, and they draw nearly the same map whichever location they are asked to explain.
- The model relies most on vegetation. Blacking it out costs 2.56 nats more than the same mask at a random position. Traffic signs (+0.04) and license plates (-0.19) do not differ from a random region.
- Pasted text can override the scene. A line of Swedish metadata moves 64% of guesses to Scandinavia, against 5% for a blank banner (Wout's experiment, 16,000 images).

![Deletion and insertion curves, and map similarity against distance](assets/map_tests.png)

Method, confidence intervals and failure cases are in [my report](docs/report.pdf).

## How it works

1. **Encode.** A frozen GeoCLIP image encoder (ViT-L/14) turns each photo into a 512-d embedding.
2. **Predict.** A velocity network (81M parameters) carries random points on the sphere to plausible locations. The guess is the medoid of the samples.
3. **Score.** Integrating the divergence of the velocity field gives the exact log density at any location, up to ODE step error.
4. **Explain.** Gradient, SmoothGrad, Integrated Gradients and Shapley values attribute that log density to image regions.
5. **Check.** Deletion and insertion tests, two sanity checks, and an experiment that removes eleven cue types found with Grounding DINO and SegFormer.

Stack: PyTorch, Hugging Face Transformers, scikit-learn, Slurm.

## My contribution

This was a three-person project at the University of Oslo. I did the explainability work and the data exploration:

- **Differentiable density** ([`flow.py`](src/g07/explain/flow.py)): rewrote the flow's log density so gradients reach the pixels, and checked it against the original code and finite differences.
- **Attribution and evaluation** ([`src/g07/explain`](src/g07/explain)): the four methods, the deletion and insertion tests, the sanity checks, and the cue detection and removal experiments, with their [tests](tests/explain) and notebooks.
- **Cluster runs**: the Slurm job chain behind the explainability results (about 43 GPU hours for the maps and curves).
- **Data exploration and embeddings** ([notebooks](notebooks)): the EDA and embeddings notebooks. The EDA showed that 79% of test images share a capture sequence with another image, which is why validation holds out whole sequences.

Jannik Rombach built the location models and the final data pipeline. Wout Sinnaeve did the text detection and text-robustness experiments.

## Quick start

Play against the model in the browser. This needs only Python 3, no GPU and no packages:

```bash
git clone https://github.com/Arman-Salahshour/Where-In-The-World.git
cd Where-In-The-World
python -m http.server 8000 -d demo   # then open http://localhost:8000
```

Run the pipeline on a small subset (Python 3.10+). It creates a virtual environment and downloads precomputed embeddings:

```bash
make          # location models, text analysis and explainability, small settings
make check    # lint and tests
```

`make` checks that the pipeline works; its numbers will not match the tables above. Those come from the full runs on a Slurm cluster, which need the trained checkpoint (not included). The explainability chain is [`scripts/run_flow_final.sh`](scripts/run_flow_final.sh).

## References

Dufour et al., [Around the World in 80 Timesteps](https://arxiv.org/abs/2412.06781), CVPR 2025 (the approach we follow). Vivanco Cepeda et al., [GeoCLIP](https://arxiv.org/abs/2309.16020), NeurIPS 2023. Astruc et al., OpenStreetView-5M, CVPR 2024.

