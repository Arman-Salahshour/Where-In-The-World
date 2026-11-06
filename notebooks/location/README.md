# Journey to the location prediciton part

One notebook per chapter, explanation from the basics to the flow matching model.

The implemented soulution builds up around the paper: Dufour er al. (2024), Around the world in 80 Timesteps.
All sources are collected in reference.bib.

## Chapters

| Part                     | Chapter | Topic                                                                     | Status  |
| ------------------------ | ------- | ------------------------------------------------------------------------- | ------- |
| A. Foundations           | 01      | The task and the data                                                     | written |
|                          | 02      | Embeddings: CLIP and GeoCLIP                                              | planned |
|                          | 03      | Baselines: kNN, classifier, regressor                                     | planned |
|                          | 04      | The sphere: lat/lon and xyz, haversine, geodesic, log and exp map         | planned |
|                          | 05      | Distributions on the sphere: vMF, mixtures, mixture density networks, NLL | planned |
|                          | 06      | Evaluation: km metrics, NLL as a proper score                             | planned |
|                          | 07      | Scaling up: 510k images, splits, the run log                              | planned |
| B. The method            | 08      | Flow matching, basics                                                     | planned |
|                          | 09      | The paper and our implementation: Riemannian flow matching on the sphere  | planned |
|                          | 10      | Exact density with the divergence                                         | planned |
| C. Replicating the paper | 11      | Step 1: the noise schedule                                                | planned |
|                          | 12      | Step 2: the network and the optimisation (residual blocks, EMA, warmup)   | planned |
|                          | 13      | Step 3: guidance and sampling (classifier free guidance, best guess rule) | planned |
| D. Our own contribution  | 14      | Calibration and uncertainty of the density                                | planned |
|                          | 15      | Extensions: retrieval augmented flow, other frozen encoders (stretch)     | planned |
| E. Closing               | 16      | Results and discussion: what worked, what did not, why                    | planned |
|                          | 17      | From notes to report                                                      | planned |
