"""Explainability (B): which image regions drive the country prediction, and can we trust that.

    model           frozen GeoCLIP encoder + country head as one differentiable model
    flow            the flow model (A) as explained model: GeoLocator, log p(location | image)
    attribution     grad, SmoothGrad, Integrated Gradients, Shapley -> (16, 16) patch maps
    faithfulness    deletion/insertion curves, random baseline, A5 evaluation
    sanity          A6: mean-map similarity, class sensitivity
    cues            Grounding DINO boxes, stuff segmentation, cue regions in the 224 crop
    cue_analysis    A7: cue shares, cue deletion; A8: agreement with the human cue
    annotate        A8: annotation file
    subset          A3: the fixed explainability subset and loaders over it
    plots, pipeline B1 figures and the few-image pipeline

`import g07.explain as E` gives everything below; cues and annotate are imported as modules.
"""

from g07.explain.attribution import (
    A5_METHODS,
    METHODS,
    attribute,
    attribute_loader,
    get_patches,
    integrated_gradients,
    regions_to_patches,
    saliency,
    shapley,
    smoothgrad,
)
from g07.explain.cue_analysis import (
    agreement,
    cue_deletion,
    cue_shares,
    pixel_map,
    pointing_hit,
    summarize_cues,
)
from g07.explain.faithfulness import (
    FAITHFULNESS_DIR,
    baseline_images,
    bootstrap_ci,
    deletion_insertion,
    evaluate_maps,
    load_maps,
    load_targets,
    patch_ranking,
    random_baseline,
    save_maps,
    save_targets,
    step_mask,
    summarize,
    target_probs,
)
from g07.explain.flow import (
    CORRECT_KM,
    FLOW_DIR,
    FLOW_EXPLAIN_DIR,
    FLOW_IDS_PATH,
    ODE_STEPS,
    GeoLocator,
    explain_dir,
    flow_predictions,
    load_explained_model,
    load_flow,
    load_locator,
    log_density,
    to_xyz,
)
from g07.explain.model import (
    HEAD_PATH,
    GeoClassifier,
    get_country_predictor_head,
    load_classifier,
    top_classes,
)
from g07.explain.pipeline import run_pipeline
from g07.explain.plots import plot_curves, plot_gradients, plot_mean_curves, plot_signed
from g07.explain.sanity import class_sensitivity, mean_map_similarity, spearman
from g07.explain.subset import (
    EXPLAIN_IDS_PATH,
    load_explain_ids,
    load_original,
    load_subset_images,
    save_explain_ids,
    select_explain,
    subset_loader,
    subset_rows,
    test_predictions,
)

__all__ = [
    "A5_METHODS",
    "CORRECT_KM",
    "FLOW_DIR",
    "FLOW_EXPLAIN_DIR",
    "FLOW_IDS_PATH",
    "ODE_STEPS",
    "GeoLocator",
    "explain_dir",
    "flow_predictions",
    "load_explained_model",
    "load_targets",
    "save_targets",
    "load_flow",
    "load_locator",
    "log_density",
    "to_xyz",
    "EXPLAIN_IDS_PATH",
    "FAITHFULNESS_DIR",
    "HEAD_PATH",
    "METHODS",
    "GeoClassifier",
    "agreement",
    "attribute",
    "attribute_loader",
    "baseline_images",
    "bootstrap_ci",
    "class_sensitivity",
    "cue_deletion",
    "cue_shares",
    "deletion_insertion",
    "evaluate_maps",
    "get_country_predictor_head",
    "get_patches",
    "integrated_gradients",
    "load_classifier",
    "load_explain_ids",
    "load_maps",
    "load_original",
    "load_subset_images",
    "mean_map_similarity",
    "patch_ranking",
    "pixel_map",
    "plot_curves",
    "plot_gradients",
    "plot_mean_curves",
    "plot_signed",
    "pointing_hit",
    "random_baseline",
    "regions_to_patches",
    "run_pipeline",
    "saliency",
    "save_explain_ids",
    "save_maps",
    "select_explain",
    "shapley",
    "smoothgrad",
    "spearman",
    "step_mask",
    "subset_loader",
    "subset_rows",
    "summarize",
    "summarize_cues",
    "target_probs",
    "test_predictions",
    "top_classes",
]
