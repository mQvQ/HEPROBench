from __future__ import annotations

import csv
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from heprobench.preprocess import STAGES, load_preprocessing_config, run_preprocessing
from heprobench.preprocessing import ops

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "preprocessing"
DATASET_CONFIGS = {
    "crc_codex.json": ("CRC-CODEX", 58),
    "aml_codex.json": ("AML-CODEX", 54),
    "mt_codex.json": ("MT-CODEX", 60),
    "spatch_codex.json": ("SPATCH-CODEX", 17),
    "nsclc_imc.json": ("NSCLC-IMC", 28),
    "hemit.json": ("HEMIT", 3),
    "crc_mihc_p1.json": ("CRC-mIHC-P1", 7),
    "crc_mihc_p2.json": ("CRC-mIHC-P2", 7),
    "stad_mihc.json": ("STAD-mIHC", 11),
}
HAS_EXTRAS = all(importlib.util.find_spec(n) is not None for n in ("PIL", "cv2", "tdigest", "sklearn", "pandas"))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class ConfigTests(unittest.TestCase):
    def test_all_dataset_configs_are_valid_and_declare_access(self) -> None:
        for filename, (name, channels) in DATASET_CONFIGS.items():
            with self.subTest(filename=filename):
                result = run_preprocessing(CONFIG_DIR / filename, dry_run=True)
                config = load_preprocessing_config(CONFIG_DIR / filename)["config"]
                self.assertEqual(result["dataset"], name)
                self.assertEqual(result["channel_count"], channels)
                self.assertNotEqual(result["access_status"], "unspecified")
                self.assertFalse(config["dataset"]["access"]["data_in_repository"])
                self.assertNotIn("reproduction", config)
                self.assertFalse(config["registration_qc"]["enabled"])
                self.assertNotIn("registration-qc", result["stages"])

    def test_cohort_settings(self) -> None:
        def cfg(name: str) -> dict:
            return load_preprocessing_config(CONFIG_DIR / name)["config"]

        self.assertEqual(cfg("crc_codex.json")["patch_qc"]["nuclear_channel"], "HOECHST2")
        self.assertEqual(cfg("crc_codex.json")["segmentation"]["boundary_channels"], ["Na-K-ATPase"])
        self.assertEqual(cfg("nsclc_imc.json")["segmentation"]["image_mpp"], 0.25)
        self.assertEqual(cfg("nsclc_imc.json")["tiling"]["retained_channel_indices"], list(range(5, 33)))
        self.assertIsNone(cfg("stad_mihc.json")["segmentation"]["image_mpp"])
        self.assertEqual(cfg("spatch_codex.json")["segmentation"]["boundary_channels"], ["HLA-A"])
        self.assertEqual(cfg("crc_mihc_p1.json")["tiling"]["edge_tiles"], "drop")
        hemit = load_preprocessing_config(CONFIG_DIR / "hemit.json")
        self.assertEqual(json.loads(hemit["channels_file"].read_text()), ["PanCK", "CD3", "DAPI"])
        self.assertEqual(hemit["config"]["patch_qc"]["nuclear_channel"], "PanCK")
        for name in DATASET_CONFIGS:
            gating = cfg(name)["gating"]
            self.assertEqual((gating["max_cells_per_marker"], gating["per_fov_cap"], gating["fit_cells"]), (500000, 20000, "all"))

    def test_templates_are_path_neutral(self) -> None:
        for path in (CONFIG_DIR / "templates").glob("*.csv"):
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                self.assertNotIn("/home/", text)
                self.assertNotIn("/data", text)
                self.assertNotIn("\\Users\\", text)
                if path.name != "crc_codex_case_splits.csv":
                    self.assertTrue("sample_001" in text or "reg001" in text)

    def test_demo_config_plan(self) -> None:
        result = run_preprocessing(ROOT / "configs" / "crc_codex_demo" / "preprocessing.json", dry_run=True)
        self.assertEqual(result["stages"], ["split", "register", "tile", "normalize", "patch-qc", "segment", "cell-extract", "gate"])
        self.assertEqual(result["channel_count"], 8)
        self.assertTrue(set(result["stages"]).issubset(STAGES))


class OperationTests(unittest.TestCase):
    def test_crc_split_rule_reproduces_case_list(self) -> None:
        rows = _read_csv(CONFIG_DIR / "templates" / "crc_codex_case_splits.csv")
        groups = [ops.group_key(r["region"], r"(reg\d{3})") for r in rows]
        assignment = ops.assign_group_splits(groups, seed=42, order="sorted")
        self.assertEqual(len(assignment), 70)
        self.assertTrue(all(assignment[g] == r["split"] for g, r in zip(groups, rows)))

    def test_split_boundaries_and_seeded_shuffle(self) -> None:
        groups = [f"g{i:02d}" for i in range(23)]
        assignment = ops.assign_group_splits(groups, seed=42)
        shuffled = np.asarray(groups, dtype=object)
        np.random.seed(42)
        np.random.shuffle(shuffled)
        first, second = int(23 * 0.7), int(23 * (0.7 + 0.1))
        expected = {g: "train" if i < first else "valid" if i < second else "test" for i, g in enumerate(shuffled)}
        self.assertEqual(assignment, expected)

    def test_padding_and_tile_origins(self) -> None:
        image = np.ones((300, 530, 2), np.uint16)
        padded = ops.pad_to_multiple(image, 256, 0)
        self.assertEqual(padded.shape, (512, 768, 2))
        self.assertEqual(int(padded[300:].max()), 0)
        self.assertEqual(len(ops.tile_origins(512, 768, 256, "pad")), 6)
        self.assertEqual(len(ops.tile_origins(300, 530, 256, "drop")), 2)

    def test_normalization_range_and_dtype(self) -> None:
        x = np.asarray([[[0, 50, 100, 1000]]], dtype=np.uint16).reshape(1, 4, 1)
        out = ops.log_normalize(x, [100.0])
        self.assertEqual(out.dtype, np.uint16)
        self.assertEqual(out.ravel().tolist(), [0, int(np.log2(1.5) * 255), 255, 255])
        self.assertEqual(ops.log_normalize(x.astype(np.float32), [100.0]).dtype, np.float32)

    def test_channel_last_hyperstack(self) -> None:
        from heprobench.preprocessing.common import channel_last

        stack = np.arange(6 * 4 * 5, dtype=np.uint16).reshape(3, 2, 4, 5)  # cycles x channels x Y x X
        out = channel_last(stack, 6)
        self.assertEqual(out.shape, (4, 5, 6))
        np.testing.assert_array_equal(out[..., 3], stack[1, 1])

    def test_stride_sample(self) -> None:
        x = np.arange(256 * 256 * 2).reshape(256, 256, 2)
        sample = ops.stride_sample(x, 2, 10000)
        self.assertEqual(sample.shape, (10000, 2))
        np.testing.assert_array_equal(sample, x.reshape(-1, 2)[::6][:10000])

    @unittest.skipUnless(HAS_EXTRAS, "preprocessing extras are not installed")
    def test_robust_nmi(self) -> None:
        from sklearn.metrics import normalized_mutual_info_score

        rng = np.random.default_rng(1)
        self.assertEqual(ops.robust_nmi(np.zeros((64, 64), np.uint8), np.zeros((64, 64), np.uint16)), 0.0)
        h = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        d = (rng.random((64, 64)) * 256).astype(np.uint16)
        import cv2

        hq = cv2.GaussianBlur(h, (0, 0), sigmaX=1.5) // 16
        dq = cv2.GaussianBlur(d, (0, 0), sigmaX=1.5) // 16
        fg = (hq > 0) | (dq > 0)
        expected = normalized_mutual_info_score(hq[fg].astype(np.uint8), dq[fg].astype(np.uint8))
        self.assertAlmostEqual(ops.robust_nmi(h, d), expected, places=12)
        self.assertAlmostEqual(ops.robust_nmi(h, h.copy()), 1.0, places=12)
        # the blur runs in the input dtype (uint8 and uint16 kernels round differently)
        self.assertNotEqual(ops.robust_nmi(h, h.astype(np.uint16)), 1.0)

    def test_gmm_sampling_rule(self) -> None:
        rng = np.random.default_rng(3)
        names = [f"fov_{i}" for i in range(4)]
        values = {n: rng.random((50 + 10 * i, 2)).astype(np.float32) for i, n in enumerate(names)}
        values["fov_0"][:, 1] = 0
        samples, totals = ops.collect_gmm_samples(names, values, max_cells_per_marker=100, per_fov_cap=20,
                                                  min_cells_to_fit=1, seed=42)
        quota = min(math.ceil(100 / 4), 20)
        self.assertEqual([len(part) for part in samples[0]], [quota] * 4)
        self.assertEqual(int(totals[1]), 3 * quota)
        again, _ = ops.collect_gmm_samples(names, values, max_cells_per_marker=100, per_fov_cap=20, min_cells_to_fit=1, seed=42)
        np.testing.assert_array_equal(np.concatenate(samples[0]), np.concatenate(again[0]))
        order = names.copy()
        generator = np.random.default_rng(42)
        generator.shuffle(order)
        first = generator.choice(np.arange(len(values[order[0]])), size=quota, replace=False)
        np.testing.assert_array_equal(samples[0][0], values[order[0]][first, 0].astype(np.float64))

    def test_mesmer_input_minmax(self) -> None:
        nuclear = np.asarray([[0.0, 10.0], [5.0, 10.0]])
        boundary = np.stack([np.asarray([[0, 1], [2, 4]]), np.asarray([[8, 0], [0, 0]])], -1)
        x = ops.mesmer_input(nuclear, boundary)
        self.assertEqual(x.shape, (1, 2, 2, 2))
        np.testing.assert_allclose(x[0, ..., 0], nuclear / (10 + 1e-6))
        np.testing.assert_allclose(x[0, ..., 1], np.maximum(boundary[..., 0] / (4 + 1e-6), boundary[..., 1] / (8 + 1e-6)))


@unittest.skipUnless(HAS_EXTRAS and importlib.util.find_spec("tifffile") is not None, "preprocessing extras are not installed")
class PipelineTests(unittest.TestCase):
    def _fixture(self, root: Path, *, edge_tiles: str = "pad", mt_style: bool = False) -> Path:
        """Three raw FOVs (300 x 530 px, 3 raw channels) with H&E, block masks and a manifest."""
        import tifffile
        from PIL import Image

        raw = root / "raw"
        masks = root / "masks"
        rows = []
        rng = np.random.default_rng(7)
        for index, split in enumerate(("train", "valid", "test")):
            sample = f"fov_{index}"
            yy, xx = np.indices((300, 530))
            nuclei = ((yy // 8 + xx // 8) % 2 == 0) & (yy % 64 < 40)
            nuclear = np.where(nuclei, 3000 + 100 * index, 50).astype(np.uint16)
            marker = np.where(xx < 265, 200, 2000).astype(np.uint16)
            other = rng.integers(0, 500, (300, 530)).astype(np.uint16)
            target = np.stack([other, nuclear, marker])  # pages: raw channels 0, 1, 2
            he = np.stack([np.where(nuclei, 90, 230), np.full((300, 530), 150), np.full((300, 530), 200)], -1).astype(np.uint8)
            (raw / sample).mkdir(parents=True)
            tifffile.imwrite(raw / sample / "target.tif", target, photometric="minisblack")
            Image.fromarray(he).save(raw / sample / "he.png")
            rows.append({"sample_id": sample, "slide_id": sample, "fov_id": sample, "group_id": sample,
                         "he_path": f"{sample}/he.png", "target_path": f"{sample}/target.tif", "split": split})
            for r in range(2):
                for c in range(3):
                    mask = np.zeros((256, 256), np.int32)
                    for k in range(16):
                        y, x = divmod(k, 4)
                        mask[y * 64 + 4 : y * 64 + 40, x * 64 + 4 : x * 64 + 40] = 1 + k + 16 * (r * 3 + c)
                    masks.mkdir(exist_ok=True)
                    np.save(masks / f"{sample}_patch_{r:03d}_{c:03d}.npy", mask)
        _write_csv(raw / "manifests" / "slides.csv", rows)
        config = {
            "extends": str(CONFIG_DIR / "_dataset_base.json"),
            "dataset": {"name": "synthetic", "root_dir": str(raw), "channel_names": ["Marker", "DNA", "Other"]},
            "registration": {"method": "pre_registered"},
            "tiling": {"raw_channel_count": 3, "retained_channel_indices": [2, 1, 0], "edge_tiles": edge_tiles},
            "normalization": {"samples_per_patch": 1000},
            "patch_qc": {"nuclear_channel": "DNA", "nuclear_std_min": 1.0, "robust_nmi_min": -1},
            "segmentation": {"method": "masks_from_directory", "masks_dir": str(masks)},
            "gating": {"min_cells_to_fit": 10},
            "output": {"root_dir": str(root / "out")},
        }
        if mt_style:
            config["patch_qc"]["std_reference"] = {"raw_channel_index": 0, "quantile": 400.0}
        path = root / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def test_pipeline_from_raw_fovs(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = run_preprocessing(self._fixture(root))
            out = root / "out"
            self.assertEqual(result["stages"], ["split", "register", "tile", "normalize", "patch-qc", "segment", "cell-extract", "gate"])
            patches = _read_csv(out / "manifests" / "patch_qc.csv")
            self.assertEqual(len(patches), 18)  # 300 x 530 padded to 512 x 768: 2 x 3 tiles per FOV
            edge = next(r for r in patches if r["fov_name"] == "fov_0" and r["fov_row"] == "1" and r["fov_col"] == "2")
            he = np.asarray(Image.open(out / edge["image_path"]).convert("RGB"))
            self.assertGreaterEqual(int(he[100:, 100:].min()), 250)  # white padding
            raw = np.load(out / edge["target_raw_path"])
            self.assertEqual(raw.dtype, np.uint16)
            self.assertEqual(int(raw[44:, :].max()), 0)  # zero padding below row 300
            norm = np.load(out / edge["target_path"])
            self.assertEqual(norm.dtype, np.uint16)
            self.assertLessEqual(int(norm.max()), 255)
            stats = json.loads((out / "normalization.json").read_text())
            self.assertEqual(stats["quantile_source"], "fitted")
            train = [r for r in patches if r["split"] == "train" and r["qc_pass"] == "1"]
            channel_stats = json.loads((out / "channel_stats.json").read_text())
            stack = np.stack([np.load(out / r["target_path"]) for r in train]).astype(np.float64)
            self.assertAlmostEqual(channel_stats["DNA"]["mean"], float(stack[..., 1].mean()), places=8)
            self.assertAlmostEqual(channel_stats["DNA"]["std"], float(stack[..., 1].std()), places=6)
            self.assertEqual(channel_stats["DNA"]["channel_idx"], 1)
            self.assertEqual(len(channel_stats["RGB"]["mean"]), 3)
            # cell table: every cell of every FOV; is_eval_cell from the QC-passing tiles
            cells = _read_csv(out / "cell_table.csv")
            self.assertEqual(len(cells), 3 * 6 * 16)
            first = next(c for c in cells if c["fov_name"] == "fov_1" and c["global_cell_id"] == "1")
            tile = np.load(out / "patches" / "target_norm" / "fov_1" / "fov_1_patch_000_000.npy")
            self.assertAlmostEqual(float(first["DNA"]), float(tile[4:40, 4:40, 1].mean()), places=4)
            self.assertAlmostEqual(float(first["centroid_y"]), 21.5, places=4)
            self.assertEqual(first["area"], str(36 * 36))
            passing = {(r["fov_name"], r["fov_row"], r["fov_col"]) for r in patches if r["qc_pass"] == "1"}
            for cell in cells:
                self.assertEqual(cell["is_eval_cell"] == "1", (cell["fov_name"], cell["patch_row"], cell["patch_col"]) in passing)
            qc = _read_csv(out / "gmm_marker_qc.csv")
            self.assertEqual([r["marker"] for r in qc], ["Marker", "DNA", "Other"])
            annotations = _read_csv(out / "cell_annotations.csv")
            self.assertEqual(len(annotations), sum(c["is_eval_cell"] == "1" for c in cells))
            self.assertIn("Marker_pos", annotations[0])
            split_rows = _read_csv(out / "splits" / "test.csv")
            self.assertTrue(split_rows and all(r["mask_path"] for r in split_rows))

    def test_complete_tiles_only_and_std_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_preprocessing(self._fixture(root, edge_tiles="drop", mt_style=True),
                              stages=["split", "register", "tile", "normalize", "patch-qc"])
            patches = _read_csv(root / "out" / "manifests" / "patch_qc.csv")
            self.assertEqual(len(patches), 3 * 2)
            row = patches[0]
            aux = np.load(root / "out" / row["qc_aux_path"])
            expected = np.std(ops.log_normalize(aux, [400.0])[..., 0])
            self.assertAlmostEqual(float(row["nuclear_std"]), float(expected), places=10)

    def test_quantiles_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = self._fixture(root)
            (root / "raw" / "q.json").write_text(json.dumps({"quantiles_99.9": {"Marker": 1000, "DNA": 3000, "Other": 400}}))
            run_preprocessing(config_path, stages=["split", "register", "tile", "normalize"],
                              overrides=["normalization.quantiles_file=q.json", "normalization.quantiles_key=quantiles_99.9"])
            stats = json.loads((root / "out" / "normalization.json").read_text())
            self.assertEqual(stats["channels"]["DNA"]["q"], 3000.0)
            row = _read_csv(root / "out" / "manifests" / "patches_normalized.csv")[0]
            raw, norm = np.load(root / "out" / row["target_raw_path"]), np.load(root / "out" / row["target_path"])
            np.testing.assert_array_equal(norm, ops.log_normalize(raw, [1000, 3000, 400]))

    def test_seeded_group_split_from_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = self._fixture(root)
            manifest = root / "raw" / "manifests" / "slides.csv"
            rows = _read_csv(manifest)
            extra = [{**rows[0], "sample_id": f"s{k}", "slide_id": f"s{k}", "fov_id": f"s{k}",
                      "group_id": f"patient_{k // 2}", "split": ""} for k in range(20)]
            _write_csv(manifest, extra)
            run_preprocessing(config_path, stages=["split"])
            out = _read_csv(root / "out" / "manifests" / "slides_with_split.csv")
            by_group: dict[str, set[str]] = {}
            for row in out:
                by_group.setdefault(row["group_id"], set()).add(row["split"])
            self.assertTrue(all(len(v) == 1 for v in by_group.values()))
            expected = ops.assign_group_splits([r["group_id"] for r in extra], seed=42)
            self.assertTrue(all(row["split"] == expected[row["group_id"]] for row in out))


if __name__ == "__main__":
    unittest.main()
