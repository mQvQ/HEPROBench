#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional


def _is_abs(path: str) -> bool:
    return os.path.isabs(path) or (len(path) > 1 and path[1] == ":" and path[0].isalpha())


def _resolve_path(base_dir: str, p: Any) -> Any:
    if not isinstance(p, str) or not p.strip():
        return p
    if _is_abs(p):
        return p
    return os.path.join(base_dir, p)


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_mapping(mapping_file: Optional[str], *, cfg_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    if not isinstance(mapping_file, str) or not mapping_file.strip():
        return None

    base_dir = cfg_dir or os.getcwd()
    mapping_path = os.path.abspath(_resolve_path(base_dir, mapping_file))
    data = _load_json(mapping_path)
    if not isinstance(data, dict):
        raise ValueError(f"mapping_file must contain a JSON object: {mapping_path}")

    pairs = data.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError(f"mapping_file must contain a non-empty pairs list: {mapping_path}")

    norm_pairs: List[Dict[str, Any]] = []
    gt_eval_markers: List[str] = []
    gt_channel_idxs: List[int] = []
    pred_channel_idxs: List[int] = []
    pred_marker_names: List[str] = []

    for i, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise ValueError(f"mapping pair #{i} must be an object: {mapping_path}")
        gt_name = str(pair.get("gt_name") or "").strip()
        pred_name = str(pair.get("pred_name") or "").strip()
        if not gt_name or not pred_name:
            raise ValueError(f"mapping pair #{i} must define gt_name and pred_name: {mapping_path}")
        try:
            gt_idx = int(pair["gt_idx"])
            pred_idx = int(pair["pred_idx"])
        except Exception as e:
            raise ValueError(f"mapping pair #{i} must define integer gt_idx/pred_idx: {mapping_path}") from e

        entry = dict(pair)
        entry["gt_name"] = gt_name
        entry["pred_name"] = pred_name
        entry["gt_idx"] = gt_idx
        entry["pred_idx"] = pred_idx
        norm_pairs.append(entry)

        gt_eval_markers.append(gt_name)
        gt_channel_idxs.append(gt_idx)
        pred_channel_idxs.append(pred_idx)
        pred_marker_names.append(pred_name)

    mapping_dir = os.path.dirname(mapping_path)
    gt_channel_names_file = _resolve_path(mapping_dir, data.get("gt_channel_names_file"))
    pred_channel_names_file = _resolve_path(mapping_dir, data.get("pred_channel_names_file"))

    out = dict(data)
    out["mapping_file"] = mapping_path
    out["pairs"] = norm_pairs
    out["gt_eval_markers"] = gt_eval_markers
    out["gt_channel_idxs"] = gt_channel_idxs
    out["pred_channel_idxs"] = pred_channel_idxs
    out["pred_marker_names"] = pred_marker_names
    out["gt_channel_names_file"] = gt_channel_names_file
    out["pred_channel_names_file"] = pred_channel_names_file
    return out


def inject_mapping_into_build_config(
    cfg: Dict[str, Any],
    *,
    mapping: Optional[Dict[str, Any]],
    include_label_markers: bool,
) -> None:
    if mapping is None:
        return

    if not cfg.get("channel_names_file") and mapping.get("gt_channel_names_file"):
        cfg["channel_names_file"] = mapping["gt_channel_names_file"]
    if not cfg.get("pred_channel_names_file") and mapping.get("pred_channel_names_file"):
        cfg["pred_channel_names_file"] = mapping["pred_channel_names_file"]

    has_map = cfg.get("channel_map") or cfg.get("gt_channel_idxs") is not None or cfg.get("pred_channel_idxs") is not None
    if not has_map:
        cfg["channel_map"] = {
            "gt_channel_idxs": list(mapping["gt_channel_idxs"]),
            "pred_channel_idxs": list(mapping["pred_channel_idxs"]),
        }

    if include_label_markers and not cfg.get("label_markers"):
        cfg["label_markers"] = list(mapping["gt_eval_markers"])


def inject_mapping_into_eval_config(cfg: Dict[str, Any], *, mapping: Optional[Dict[str, Any]]) -> None:
    if mapping is None:
        return
    if not cfg.get("markers"):
        cfg["markers"] = list(mapping["gt_eval_markers"])
    if not cfg.get("feature_channels"):
        cfg["feature_channels"] = list(mapping["gt_eval_markers"])


def mapping_for_h5ad_uns(mapping: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if mapping is None:
        return None
    return {
        "mapping_file": str(mapping["mapping_file"]),
        "cohort": mapping.get("cohort"),
        "selection_policy": mapping.get("selection_policy"),
        "gt_eval_markers": list(mapping["gt_eval_markers"]),
        "gt_channel_idxs": list(mapping["gt_channel_idxs"]),
        "pred_channel_idxs": list(mapping["pred_channel_idxs"]),
        "pred_marker_names": list(mapping["pred_marker_names"]),
        "pair_strings": [
            f'{pair["gt_name"]}[{pair["gt_idx"]}] -> {pair["pred_name"]}[{pair["pred_idx"]}]'
            for pair in mapping["pairs"]
        ],
        "pairs_json": json.dumps(mapping["pairs"], ensure_ascii=False),
    }
