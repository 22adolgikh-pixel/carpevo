import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import border_scale as KS


def _make_synthetic_band(period_px: int, height: int = 24, n_repeats: int = 12, phase: int = 0, noise_std: float = 0.0) -> np.ndarray:
    """Синтетическая полоса с S-образным мотивом заданного периода и фазы."""
    unit = np.zeros((height, period_px, 3), dtype=np.uint8)
    unit[:, :, :] = [35, 45, 165]  # тёплый красный фон (BGR)
    # Асимметричный S-мотив внутри периода
    q = max(2, period_px // 4)
    unit[4 : height // 2, q : 2 * q, :] = [215, 210, 195]
    unit[height // 2 : height - 4, period_px - 2 * q : period_px - q, :] = [215, 210, 195]
    unit[height // 3 : 2 * height // 3, q : period_px - q, :] = [25, 35, 110]
    strip = np.tile(unit, (1, n_repeats + 2, 1))
    strip = strip[:, phase : phase + period_px * n_repeats, :]
    if noise_std > 0:
        rng = np.random.default_rng(42)
        noisy = strip.astype(np.float32) + rng.normal(0.0, noise_std, size=strip.shape)
        strip = np.clip(noisy, 0, 255).astype(np.uint8)
    return strip


class TestKnotScale(unittest.TestCase):
    def test_clean_anisotropic_xy_within_1px(self):
        """На чистой синтетике с разным шагом по X и Y период восстанавливается в пределах 1 px."""
        px_true, py_true = 30, 24
        n_cells = 15  # sx=2.0, sy=1.6
        top = _make_synthetic_band(px_true, n_repeats=14, phase=5)
        bot = _make_synthetic_band(px_true, n_repeats=14, phase=11)
        left = _make_synthetic_band(py_true, n_repeats=16, phase=3)
        right = _make_synthetic_band(py_true, n_repeats=16, phase=9)

        rx = [dict(KS.estimate_band_period(b), side=s) for s, b in (("top", top), ("bot", bot))]
        ry = [dict(KS.estimate_band_period(b), side=s) for s, b in (("left", left), ("right", right))]

        for r in rx:
            self.assertTrue(r["found"])
            self.assertLessEqual(abs(r["period_px"] - px_true), 1.0)
        for r in ry:
            self.assertTrue(r["found"])
            self.assertLessEqual(abs(r["period_px"] - py_true), 1.0)

        ax = KS.estimate_axis_scale(rx, cells_per_period=n_cells, scheme_id="synth_s")
        ay = KS.estimate_axis_scale(ry, cells_per_period=n_cells, scheme_id="synth_s")
        self.assertAlmostEqual(ax["px_per_cell"], 2.0, delta=0.07)
        self.assertAlmostEqual(ay["px_per_cell"], 1.6, delta=0.07)
        self.assertFalse(ax["side_conflict"])
        self.assertFalse(ay["side_conflict"])

    def test_noisy_and_cropped_band(self):
        """При шуме и обрезке фазы масштаб и сдвиг восстанавливаются корректно."""
        p_true = 36
        band = _make_synthetic_band(p_true, n_repeats=12, phase=14, noise_std=10.0)
        res = KS.estimate_band_period(band)
        self.assertTrue(res["found"])
        self.assertLessEqual(abs(res["period_px"] - p_true), 1.5)
        self.assertLessEqual(abs(res["last_repeat_drift_px"]), 4.0)

    def test_half_double_period_ambiguity(self):
        """Полоса с чередованием цвета каждые 2 повтора (P и 2P) помечается как ambiguous."""
        p_geom = 24
        u1 = _make_synthetic_band(p_geom, n_repeats=1, phase=0)
        u2 = u1.copy()
        # Лёгкое отличие цвета на каждом втором повторе -> 2P становится сильным кандидатом
        u2[:, :, 0] = np.clip(u2[:, :, 0].astype(np.int16) + 25, 0, 255).astype(np.uint8)
        pair = np.concatenate([u1, u2], axis=1)
        band = np.tile(pair, (1, 8, 1))
        res = KS.estimate_band_period(band)
        self.assertTrue(res["found"])
        self.assertTrue(res["ambiguous"])
        self.assertGreaterEqual(len(res["candidates"]), 2)
        cand_periods = [c["period_px"] for c in res["candidates"]]
        self.assertTrue(any(abs(p - p_geom) <= 1.5 for p in cand_periods))
        self.assertTrue(any(abs(p - 2 * p_geom) <= 1.5 for p in cand_periods))

    def test_empty_and_small_bands(self):
        """Пустая и слишком маленькая полосы не дают ложной оценки."""
        flat = np.full((24, 300, 3), 120, dtype=np.uint8)
        res_flat = KS.estimate_band_period(flat)
        self.assertFalse(res_flat["found"])
        self.assertEqual(res_flat["status"], "undefined")
        self.assertEqual(res_flat["reason"], "empty_or_flat_band")

        tiny = np.zeros((3, 10, 3), dtype=np.uint8)
        res_tiny = KS.estimate_band_period(tiny)
        self.assertFalse(res_tiny["found"])
        self.assertEqual(res_tiny["reason"], "band_too_small")

    def test_side_conflict_and_unknown_n(self):
        """Конфликт противоположных сторон и неизвестное N оставляют сетку условной."""
        b1 = _make_synthetic_band(24, n_repeats=12)
        b2 = _make_synthetic_band(34, n_repeats=10)
        r1 = dict(KS.estimate_band_period(b1), side="top")
        r2 = dict(KS.estimate_band_period(b2), side="bot")
        ax = KS.estimate_axis_scale([r1, r2], cells_per_period=None)
        self.assertTrue(ax["side_conflict"])
        self.assertIsNone(ax["px_per_cell"])
        self.assertEqual(ax["status"], "conditional")

    def test_field_verification_agreement_and_conflict(self):
        """Проверка по полю фиксирует согласие и конфликт независимо от каймы."""
        marks = [
            {"id": "m1", "scheme_id": "t40_f03", "scheme_w": 21, "scheme_h": 21, "box": [0.3, 0.3, 42.0 / 1000.0, 42.0 / 1600.0]},
            {"id": "m2", "scheme_id": "t40_f03", "scheme_w": 21, "scheme_h": 21, "box": [0.5, 0.5, 42.0 / 1000.0, 42.0 / 1600.0]},
        ]
        ok = KS.verify_field_scale(marks, (1000, 1600), sx_px_per_cell=2.0, sy_px_per_cell=2.0)
        self.assertTrue(ok["checked"])
        self.assertFalse(ok["field_conflict"])

        bad = KS.verify_field_scale(marks, (1000, 1600), sx_px_per_cell=1.3, sy_px_per_cell=1.3)
        self.assertTrue(bad["checked"])
        self.assertTrue(bad["field_conflict"])

    def test_contract_physical_density_guard_and_manual_lock(self):
        """Физическая плотность узлов не выводится без cell_to_knot_confirmed и размеров в см."""
        ax = {"status": "conditional", "period_px": 29.36, "px_per_cell": 1.4, "confidence": 0.8}
        ay = {"status": "conditional", "period_px": 28.85, "px_per_cell": 1.37, "confidence": 0.8}
        fc = {"checked": False, "field_conflict": False}

        c_no_knot = KS.build_scale_contract(
            rug_id="test_rug",
            rect_version="rect_v1",
            image_size_px=(978, 1600),
            bands=[],
            axis_x=ax,
            axis_y=ay,
            field_check=fc,
            cell_to_knot_confirmed=False,
            physical_size_cm=(120.0, 200.0),
        )
        self.assertIsNone(c_no_knot["physical_density"])
        self.assertEqual(c_no_knot["status"], "conditional")

        c_locked = KS.build_scale_contract(
            rug_id="test_rug",
            rect_version="rect_v1",
            image_size_px=(978, 1600),
            bands=[],
            axis_x=ax,
            axis_y=ay,
            field_check=fc,
            manual_lock={"locked": True, "lock_type": "manual_confirm", "locked_by": "owner", "locked_at": "2026-12-22"},
            cell_to_knot_confirmed=True,
            physical_size_cm=(120.0, 200.0),
        )
        self.assertEqual(c_locked["status"], "confirmed")
        self.assertIsNotNone(c_locked["physical_density"])


if __name__ == "__main__":
    unittest.main()
