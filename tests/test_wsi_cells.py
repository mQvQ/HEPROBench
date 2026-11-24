from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from heprobench import clinical_cells as cc
from heprobench import wsi

HAS_SKIMAGE = importlib.util.find_spec("skimage") is not None
HAS_H5PY = importlib.util.find_spec("h5py") is not None


class FakeSlide:
    """Minimal OpenSlide stand-in: a level-0 RGB array and downsampled levels."""

    def __init__(self, image: np.ndarray, mpp: tuple[float, float] | None, downsamples=(1, 4)):
        from PIL import Image

        self.levels = [image]
        for ds in downsamples[1:]:
            h, w = image.shape[0] // ds, image.shape[1] // ds
            self.levels.append(np.asarray(Image.fromarray(image).resize((w, h), Image.Resampling.BOX)))
        self.level_downsamples = [float(ds) for ds in downsamples]
        self.level_dimensions = [(im.shape[1], im.shape[0]) for im in self.levels]
        self.dimensions = self.level_dimensions[0]
        self.properties = {} if mpp is None else {"openslide.mpp-x": str(mpp[0]), "openslide.mpp-y": str(mpp[1])}

    def get_best_level_for_downsample(self, downsample: float) -> int:
        return max(i for i, ds in enumerate(self.level_downsamples) if ds <= downsample)

    def read_region(self, location, level, size):
        from PIL import Image

        ds = self.level_downsamples[level]
        x0, y0 = int(round(location[0] / ds)), int(round(location[1] / ds))
        out = np.full((size[1], size[0], 4), 255, np.uint8)
        src = self.levels[level]
        ys, xs = slice(max(0, y0), min(src.shape[0], y0 + size[1])), slice(max(0, x0), min(src.shape[1], x0 + size[0]))
        out[ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0, :3] = src[ys, xs]
        return Image.fromarray(out, "RGBA")


def _slide_image() -> np.ndarray:
    image = np.full((1536, 2048, 3), 245, np.uint8)  # background (mean > 240)
    image[:, :1024] = (200, 120, 170)  # tissue in the left half
    return image


class WsiTests(unittest.TestCase):
    def test_tissue_rule(self) -> None:
        rgb = np.asarray([[[200, 120, 170], [245, 245, 245], [10, 10, 10], [100, 105, 110], [100, 100, 113]]], np.uint8)
        self.assertEqual(wsi.rgb_tissue(rgb).tolist(), [[True, False, False, False, True]])

    def test_mpp_and_isotropy(self) -> None:
        self.assertIsNone(wsi.slide_mpp({"openslide.mpp-x": "0.25"}))
        self.assertEqual(wsi.slide_mpp({"openslide.mpp-x": "0.25", "openslide.mpp-y": "0.2501"}), (0.25, 0.2501))
        self.assertTrue(wsi.is_isotropic(0.25, 0.2501))
        self.assertFalse(wsi.is_isotropic(0.25, 0.26))

    def test_cut_geometry(self) -> None:
        g = wsi.cut_geometry([1, 4, 16], (40000, 30000), 0.2525, 0.2525, 1000.0, 2000.0)
        self.assertEqual((g["level"], g["read_width"], g["read_height"]), (0, 507, 507))
        self.assertEqual((g["x_l0"], g["y_l0"]), (round(1000 - 507 / 2), round(2000 - 507 / 2)))
        self.assertAlmostEqual(g["actual_mpp_x"], 507 * 0.2525 / 256)
        g = wsi.cut_geometry([1, 2, 4], (40000, 30000), 0.2325, 0.2325, 5000.0, 5000.0)
        self.assertEqual((g["level"], g["read_width"]), (1, round(256 * 0.5 / (0.2325 * 2))))
        self.assertFalse(g["upscaling"])
        self.assertTrue(wsi.cut_geometry([1], (300, 300), 0.5, 0.5, 10.0, 10.0)["out_of_bounds"])

    def test_seeded_sampling(self) -> None:
        cells = [(r, c) for r in range(30) for c in range(30)]
        picked = wsi.sample_cells(cells, "TCGA-XX-0000-01Z-00-DX1", 512)
        rng = np.random.default_rng(int(hashlib.sha256(b"TCGA-XX-0000-01Z-00-DX1").hexdigest()[:16], 16))
        self.assertEqual(picked, [cells[i] for i in sorted(rng.choice(900, size=512, replace=False))])
        self.assertEqual(wsi.sample_cells(cells[:10], "x", 512), cells[:10])

    def test_extract_slide_grid_and_supplied_centres(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            slide = FakeSlide(_slide_image(), (0.5, 0.5))
            record = wsi.extract_slide(slide, "TCGA-XX-0001-01Z-00-DX1", out, {"n_patches": 10})
            self.assertEqual(record["state"], "complete")
            self.assertEqual(record["tissue_cells"], 6 * 4)  # 128 um cells = 256 px; tissue in the left 4 of 8 columns
            self.assertEqual(record["n_patches"], 10)
            self.assertEqual(record["patient"], "TCGA-XX-0001")
            manifest = json.loads((out / "TCGA-XX-0001-01Z-00-DX1" / "manifest.json").read_text())
            first = manifest["patches"][0]
            self.assertLess(int(first["patch_id"].split("_")[1]), 4)
            self.assertEqual((first["read_width"], first["level"]), (256, 0))
            image = Image.open(out / "TCGA-XX-0001-01Z-00-DX1" / first["filename"])
            self.assertEqual((image.size, image.format), ((256, 256), "JPEG"))
            centres = [{"patch_id": "a", "center_x": 300.0, "center_y": 300.0},
                       {"patch_id": "edge", "center_x": 10.0, "center_y": 10.0}]
            record = wsi.extract_slide(FakeSlide(_slide_image(), (0.25, 0.25)), "s2", out, {}, centres=centres)
            self.assertEqual((record["n_patches"], record["out_of_bounds_excluded"]), (1, 1))
            patch = json.loads((out / "s2" / "manifest.json").read_text())["patches"][0]
            self.assertEqual(patch["read_width"], 512)
            self.assertEqual(wsi.extract_slide(FakeSlide(_slide_image(), None), "s3", out, {})["reason"], "missing native MPP")
            self.assertEqual(wsi.extract_slide(FakeSlide(_slide_image(), (0.25, 0.27)), "s4", out, {})["reason"], "anisotropic MPP")


def _patch_fixture() -> tuple[np.ndarray, np.ndarray]:
    """RGB patch with tissue on the left 192 columns and nuclei on a grid; matching nucleus labels."""
    rgb = np.full((256, 256, 3), 245, np.uint8)
    rgb[:, :192] = (200, 120, 170)
    nuclei = np.zeros((256, 256), np.int32)
    k = 0
    for y in range(8, 256, 32):
        for x in range(8, 256, 32):
            k += 1
            nuclei[y : y + 6, x : x + 6] = k
    return rgb, nuclei


@unittest.skipUnless(HAS_SKIMAGE, "scikit-image is not installed")
class CellFeatureTests(unittest.TestCase):
    def test_geometry_and_cell_values(self) -> None:
        rgb, nuclei = _patch_fixture()
        mask, interior = cc.tissue_support(rgb)
        self.assertFalse(mask[:16].any() or mask[:, :16].any())
        self.assertTrue(mask[16:240, 16:192].all())
        cells, good, tissue = cc.cell_geometry(mask, interior, nuclei, mpp=0.5)
        # territory = nucleus dilated by 10 px; eligible cells lie fully in tissue and in the inner frame
        values = np.zeros((256, 256, 2), np.uint8)
        values[..., 0] = 100
        values[:, 96:, 1] = 50
        out = cc.aggregate_cells(values, mask, cells, good, tissue)
        expected = []
        for cid in good:
            sel = (cells == cid) & mask
            expected.append([values[..., 0][sel].mean(), values[..., 1][sel].mean()])
        np.testing.assert_allclose(out, np.asarray(expected, np.float32), rtol=1e-6)
        centres = {cid: np.argwhere(nuclei == cid).mean(0) for cid in good}
        self.assertTrue(all(16 <= cy and 16 <= cx < 192 for cy, cx in centres.values()))
        self.assertNotIn(1, good)  # touches the patch edge
        _, info, _ = cc.cell_values(values, mask, interior, nuclei, 0.5)
        self.assertEqual(info["detected"], 64)
        self.assertEqual(info["eligible"], len(good))

    def test_grid_and_pixel_units(self) -> None:
        rgb, _ = _patch_fixture()
        mask, _ = cc.tissue_support(rgb)
        values = np.full((256, 256, 1), 7, np.uint8)
        grid, g = cc.grid_values(values, mask, 0.5)
        self.assertEqual(g, 16)
        self.assertEqual(len(grid), 14 * 11)  # inner 224 px: 14 rows; tissue columns 16..191: 11 full squares
        self.assertTrue(np.all(grid == 7))
        hist = cc.pixel_histogram(values, mask)
        self.assertEqual(int(hist[0, 7]), int(mask.sum()))

    def test_slide_feature_columns(self) -> None:
        channels = ["DAPI", "CD3", "PANCK"]
        cells = np.asarray([[10, 20, 200], [10, 80, 30], [10, 90, 40]], np.float32)
        grid = np.asarray([[5, 30, 100]], np.float32)
        gates = {("cell", "CD3"): {"eligible": True, "virtual_quantile_cutoff": 50.0},
                 ("cell", "PANCK"): {"eligible": False, "virtual_quantile_cutoff": None}}
        row = cc.slide_feature_row(slide="TCGA-XX-0001-01Z", patient="TCGA-XX-0001", channels=channels, cells=cells,
                                   grid=grid, hist=None, n_patches=4, n_cells_detected=9, tissue_pixels=100,
                                   tissue_area_mm2=0.5, mpp_x=0.5, mpp_y=0.5, gates=gates)
        for key in ("patient", "slide", "cell__mean__CD3", "cell__positive_fraction__CD3", "grid__mean__CD3",
                    "n_cells_detected", "n_patches"):
            self.assertIn(key, row)
        self.assertNotIn("cell__mean__DAPI", row)
        self.assertAlmostEqual(row["cell__mean__CD3"], float(np.mean([20, 80, 90])), places=5)
        self.assertAlmostEqual(row["cell__positive_fraction__CD3"], 2 / 3)
        self.assertAlmostEqual(row["cell__positive_density__CD3"], 4.0)
        self.assertIsNone(row["cell__positive_fraction__PANCK"])
        self.assertEqual(row["cell__q90__PANCK"], float(np.quantile([200, 30, 40], 0.9)))

    def test_gate_fit_and_eligibility(self) -> None:
        rng = np.random.default_rng(0)
        reference = np.concatenate([rng.normal(30, 8, 4000), rng.normal(150, 15, 1000)]).clip(0, 255)
        virtual = np.concatenate([rng.normal(20, 5, 4000), rng.normal(90, 10, 1000)]).clip(0, 255)
        gate = cc.fit_gate(reference, virtual)
        self.assertTrue(gate["eligible"])
        self.assertTrue(30 < gate["gt_monotone_cutoff"] < 150)
        self.assertAlmostEqual(gate["gt_positive_fraction"], float((reference > gate["gt_monotone_cutoff"]).mean()))
        self.assertAlmostEqual(gate["virtual_quantile_cutoff"], float(np.quantile(virtual, 1 - gate["gt_positive_fraction"])))
        reviewed = cc.review_gate(gate, reference, virtual)
        self.assertTrue(reviewed["eligible"])
        self.assertLessEqual(abs(reviewed["virtual_gt_prevalence_difference"]), 0.05)
        few = cc.review_gate(gate, reference, virtual, min_positive=10**6)
        self.assertFalse(few["eligible"])
        rare = np.concatenate([rng.normal(30, 8, 9990), rng.normal(200, 5, 10)]).clip(0, 255)
        self.assertFalse(cc.fit_gate(rare, rare)["eligible"])  # smaller component weight < 0.01
        gates = cc.fit_gates({"cell": (np.stack([reference, reference], 1), np.stack([virtual, virtual], 1))}, ["DAPI", "CD3"])
        self.assertEqual([(g["unit"], g["marker"]) for g in gates], [("cell", "CD3")])

    def test_development_selection(self) -> None:
        rows = [{"case_name": f"c{i % 2}", "image_path": f"p{i:03d}.jpg"} for i in range(40)]
        selected = cc.select_development_patches(rows, per_group=4)
        self.assertEqual(len(selected), 8)
        self.assertEqual([r["image_path"] for r in selected[:4]], ["p000.jpg", "p012.jpg", "p026.jpg", "p038.jpg"])

    @unittest.skipUnless(HAS_H5PY, "h5py is not installed")
    def test_cell_features_command(self) -> None:
        import h5py
        from PIL import Image

        rgb, nuclei = _patch_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            slide = "TCGA-XX-0001-01Z-00-DX1"
            (root / "patches" / slide).mkdir(parents=True)
            (root / "labels" / slide).mkdir(parents=True)
            records = []
            for k in range(2):
                Image.fromarray(rgb).save(root / "patches" / slide / f"0_{k}.jpeg", quality=95)
                np.save(root / "labels" / slide / f"0_{k}.npy", nuclei)
                records.append({"patch_id": f"0_{k}", "filename": f"0_{k}.jpeg", "actual_mpp_x": 0.5, "actual_mpp_y": 0.5})
            (root / "patches" / slide / "manifest.json").write_text(json.dumps({"slide": slide, "patches": records}))
            pred = np.zeros((2, 256, 256, 3), np.uint8)
            pred[..., 1] = 60
            pred[1, ..., 1] = 120
            (root / "pred").mkdir()
            with h5py.File(root / "pred" / f"{slide}.h5", "w") as h:
                h.create_dataset("data/pred", data=pred)
                h.create_dataset("data/image_paths", data=np.array([f"{slide}/0_1.jpeg", f"{slide}/0_0.jpeg"], dtype=object),
                                 dtype=h5py.string_dtype())
                h["data/pred"][0, ..., 1] = 120
                h["data/pred"][1, ..., 1] = 60
                h.create_dataset("data/channel_names", data=np.array(["DAPI", "CD3", "PANCK"], dtype=object),
                                 dtype=h5py.string_dtype())
            (root / "gates.json").write_text(json.dumps([{"unit": "cell", "marker": "CD3", "eligible": True,
                                                          "virtual_quantile_cutoff": 100.0}]))
            config = {"schema_version": "heprobench_cell_features_v1", "cohort": "TEST", "patches_dir": "patches",
                      "predictions": {"m": "pred"}, "gates": {"m": "gates.json"},
                      "nuclei": {"source": "labels_dir", "labels_dir": "labels"}, "output_dir": "out"}
            (root / "config.json").write_text(json.dumps(config))
            result = cc.run_cell_features(root / "config.json")
            with open(result["tables"]["m"], encoding="utf-8", newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual((row["slide"], row["patient"], row["n_patches"], row["n_cells_detected"]),
                             (slide, "TCGA-XX-0001", "2", "128"))
            self.assertAlmostEqual(float(row["cell__mean__CD3"]), 90.0, places=4)
            self.assertAlmostEqual(float(row["cell__positive_fraction__CD3"]), 0.5)
            self.assertAlmostEqual(float(row["grid__mean__CD3"]), 90.0, places=4)
            self.assertAlmostEqual(float(row["pixel__mean__CD3"]), 90.0, places=4)
            self.assertNotIn("cell__mean__DAPI", row)
            self.assertTrue((root / "out" / "geometry" / f"{slide}.h5").is_file())


if __name__ == "__main__":
    unittest.main()
