"""Shared experiment configuration and registry helpers."""

from __future__ import annotations

import pathlib
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from kernel_methods.classifiers import (
    FisherVectorClassifier,
    FisherVectorHOGClassifier,
    KernelRidgeClassifier,
    KernelSVM,
    MKLRidgeClassifier,
    OneVsOneKernelRidgeClassifier,
    RFFRidgeClassifier,
)
from kernel_methods.kernels import (
    ckn_kernel,
    color_hog_chi2_kernel,
    color_hog_intersection_kernel,
    color_hog_polynomial_kernel,
    covariance_kernel,
    hog_chi2_kernel,
    hog_ckn_concat_kernel,
    hog_intersection_kernel,
    hog_polynomial_kernel,
    hog_rbf_kernel,
    hog_scat_ckn_concat_kernel,
    hog_scat_ckn_cov_concat_kernel,
    late_fusion_hog_scat_cov_ckn_kernel,
    linear_kernel,
    patch_matching_rbf_kernel,
    patch_polynomial_kernel,
    patch_rbf_kernel,
    rbf_kernel,
    scattering_ckn_concat_kernel,
    scattering_kernel,
)

KERNEL_MAP = {
    "linear_kernel": linear_kernel,
    "rbf_kernel": rbf_kernel,
    "patch_rbf_kernel": patch_rbf_kernel,
    "patch_polynomial_kernel": patch_polynomial_kernel,
    "patch_matching_rbf_kernel": patch_matching_rbf_kernel,
    "hog_rbf_kernel": hog_rbf_kernel,
    "hog_polynomial_kernel": hog_polynomial_kernel,
    "hog_chi2_kernel": hog_chi2_kernel,
    "hog_intersection_kernel": hog_intersection_kernel,
    "color_hog_polynomial_kernel": color_hog_polynomial_kernel,
    "color_hog_chi2_kernel": color_hog_chi2_kernel,
    "color_hog_intersection_kernel": color_hog_intersection_kernel,
    "ckn_kernel": ckn_kernel,
    "hog_ckn_concat_kernel": hog_ckn_concat_kernel,
    "scattering_kernel": scattering_kernel,
    "scattering_ckn_concat_kernel": scattering_ckn_concat_kernel,
    "hog_scat_ckn_concat_kernel": hog_scat_ckn_concat_kernel,
    "covariance_kernel": covariance_kernel,
    "hog_scat_ckn_cov_concat_kernel": hog_scat_ckn_cov_concat_kernel,
    "late_fusion_hog_scat_cov_ckn_kernel": late_fusion_hog_scat_cov_ckn_kernel,
}

CLASSIFIER_MAP = {
    "ridge": KernelRidgeClassifier,
    "svm": KernelSVM,
    "ovo_ridge": OneVsOneKernelRidgeClassifier,
    "fisher_vector": FisherVectorClassifier,
    "fisher_vector_hog": FisherVectorHOGClassifier,
    "rff": RFFRidgeClassifier,
    "mkl": MKLRidgeClassifier,
}


def _normalize_aug_section(section: Any) -> Any:
    if isinstance(section, dict):
        normalized = deepcopy(section)
        normalized.setdefault("enabled", True)
        return normalized
    return bool(section)


def _normalize_augmentation_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    normalized = deepcopy(config or {})
    normalized.setdefault("flips", False)
    normalized["crops"] = _normalize_aug_section(normalized.get("crops", False))
    normalized["jitter"] = _normalize_aug_section(normalized.get("jitter", False))
    normalized["mixup"] = _normalize_aug_section(normalized.get("mixup", False))
    return normalized


def resolve_shared_augmentation_config(
    experiments: List[Dict[str, Any]],
    *,
    flips_override: Optional[bool] = None,
    crops_override: Optional[bool] = None,
    jitter_override: Optional[bool] = None,
) -> Dict[str, Any]:
    """Resolve one shared augmentation policy for a set of experiments."""
    normalized = [
        _normalize_augmentation_config(exp.get("augmentation")) for exp in experiments
    ]
    if not normalized:
        config = _normalize_augmentation_config(None)
    else:
        first = normalized[0]
        if any(conf != first for conf in normalized[1:]):
            raise ValueError(
                "All experiments in a single run must share the same augmentation config. "
                "Use CLI overrides or run them separately."
            )
        config = deepcopy(first)

    if flips_override is not None:
        config["flips"] = flips_override

    if crops_override is not None:
        if isinstance(config["crops"], dict):
            config["crops"]["enabled"] = crops_override
        else:
            config["crops"] = crops_override

    if jitter_override is not None:
        if isinstance(config["jitter"], dict):
            config["jitter"]["enabled"] = jitter_override
        else:
            config["jitter"] = jitter_override

    return config


def resolve_kernel(
    exp: Dict[str, Any],
) -> Tuple[Optional[Callable[..., Any]], Optional[str]]:
    """Resolve a kernel function from an experiment definition."""
    k_name = exp.get("kernel_func")
    if k_name is None or k_name == "none":
        return None, None
    if k_name == "combined":
        components = exp.get("components", [])
        if not components:
            return None, "'combined' kernel requires a 'components' list"
        funcs = []
        weights = []
        kw_list = []
        for component in components:
            component_name = component.get("kernel_func")
            if component_name not in KERNEL_MAP:
                return None, f"component kernel '{component_name}' not found"
            funcs.append(KERNEL_MAP[component_name])
            weights.append(component.get("weight", 1.0))
            kw_list.append(component.get("kwargs", {}))
        from kernel_methods.kernels import make_combined_kernel

        return make_combined_kernel(funcs, weights, kw_list), None
    if k_name not in KERNEL_MAP:
        return None, f"kernel '{k_name}' not found"
    return KERNEL_MAP[k_name], None


def build_classifier(exp: Dict[str, Any]) -> type:
    """Resolve a classifier class from an experiment definition."""
    classifier_name = exp.get("classifier", "ridge")
    classifier_cls = CLASSIFIER_MAP.get(classifier_name)
    if classifier_cls is None:
        raise ValueError(
            f"Unknown classifier '{classifier_name}'. Choose from: {list(CLASSIFIER_MAP)}"
        )
    return classifier_cls


def load_experiment_configs(
    config_path: str,
    experiment_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Load experiment definitions from a config file or a config directory."""
    config_dir = pathlib.Path(config_path)
    experiments: List[Dict[str, Any]] = []

    if config_dir.is_file():
        files = [config_dir]
    else:
        files = []
        if experiment_names:
            for exp_name in experiment_names:
                path = pathlib.Path(exp_name)
                if path.suffix not in {".yaml", ".yml"}:
                    path = path.with_suffix(".yaml")
                files.append(config_dir / path)
        else:
            available = list(config_dir.glob("*.yaml")) + list(config_dir.glob("*.yml"))
            if available:
                linear_default = config_dir / "linear.yaml"
                files = (
                    [linear_default] if linear_default in available else [available[0]]
                )

    for file_path in sorted(files):
        if not file_path.exists():
            raise FileNotFoundError(f"Experiment config {file_path} not found.")
        with open(file_path, "r") as handle:
            exp = yaml.safe_load(handle)
        if exp:
            experiments.append(exp)

    return experiments
