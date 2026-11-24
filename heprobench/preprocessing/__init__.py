"""Multiplex/H&E preprocessing of the benchmark datasets (``python -m heprobench preprocess``).

Stages: split, register, registration-qc (optional), tile, normalize, patch-qc,
segment, cell-extract and gate. Cohort settings live in
``configs/preprocessing/<dataset>.json``; see ``docs/preprocessing.md``.
"""
from .common import SCHEMA_VERSION, STAGES, load_preprocessing_config
from .ops import (
    assign_group_splits,
    collect_gmm_samples,
    group_key,
    log_normalize,
    mesmer_input,
    minmax,
    pad_to_multiple,
    plain_nmi,
    robust_nmi,
    separation,
    stride_sample,
    tile_origins,
)
from .pipeline import run_preprocessing, validate_preprocessing_config

__all__ = [
    "SCHEMA_VERSION",
    "STAGES",
    "assign_group_splits",
    "collect_gmm_samples",
    "group_key",
    "load_preprocessing_config",
    "log_normalize",
    "mesmer_input",
    "minmax",
    "pad_to_multiple",
    "plain_nmi",
    "robust_nmi",
    "run_preprocessing",
    "separation",
    "stride_sample",
    "tile_origins",
    "validate_preprocessing_config",
]
