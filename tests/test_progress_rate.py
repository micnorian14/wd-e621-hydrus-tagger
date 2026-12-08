"""Tests for the files-per-second rate on the progress line."""
import importlib
import io
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
console = importlib.import_module("wd-hydrus-tagger.console")


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class RateTextTests(unittest.TestCase):
    def test_wording_decimals_and_start(self):
        self.assertEqual(console.rate_text(None), "?file/s")
        self.assertEqual(console.rate_text(2.333), "2.33file/s")
        self.assertEqual(console.rate_text(1.0), "1.00file/s")
        # Slower than one a second: seconds per file, as tqdm (dedupe tool) shows it.
        self.assertEqual(console.rate_text(0.4), "2.50s/file")


class ProgressRateTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        patcher = mock.patch.object(console.time, "monotonic", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)
        saved = console.force_color
        console.force_color = False
        self.addCleanup(setattr, console, "force_color", saved)

    def bar(self, total, **kw):
        return console.Progress(total, label="Dry run", stream=io.StringIO(), interactive=False, **kw)

    def test_start_shows_unknown_rate(self):
        p = self.bar(32533)
        self.assertTrue(p.line(120).endswith(" | 0:00 (?file/s)"))

    def test_rate_in_eta_parentheses(self):
        p = self.bar(32533)
        for _ in range(77):
            self.clock.t += 0.43
            p.update("tagged")
        self.assertEqual(p.line(120), "Dry run [------------------------------] 77/32533 0% | ok 77 | 0:33 (~3:52:36 left, 2.33file/s)")

    def test_finished_shows_rate_without_left(self):
        p = self.bar(3)
        for _ in range(3):
            self.clock.t += 0.5
            p.update("tagged")
        self.assertTrue(p.line(120).endswith(" | 0:01 (2.00file/s)"))

    def test_rate_is_bright_yellow(self):
        p = self.bar(100)
        self.clock.t += 0.5
        p.update("tagged")
        self.assertIn(console.BRIGHT_YELLOW + "2.00file/s" + console.RESET, p.line(120, color=True))
        self.assertIn(console.BRIGHT_YELLOW + "?file/s" + console.RESET, self.bar(100).line(120, color=True))

    def test_line_fits_80_column_window(self):
        p = self.bar(32533)
        for i in range(77):
            self.clock.t += 0.43
            p.update("skipped" if i % 9 == 0 else "tagged")
        line = p.line(79)
        self.assertLessEqual(len(line), 79)
        self.assertIn("2.33file/s)", line)

    def test_smoothing_matches_tqdm(self):
        try:
            from tqdm.std import EMA
        except ImportError:
            self.skipTest("tqdm not installed")
        p = self.bar(10000)
        ema_dn, ema_dt = EMA(console.RATE_SMOOTHING), EMA(console.RATE_SMOOTHING)
        last_t = self.clock.t
        steps = [1.2, 1.1, 1.3, 0.2, 0.2, 0.9, 1.0, 1.1, 3.0, 0.1, 0.4, 0.5]
        for step in steps:
            self.clock.t += step
            p.update("tagged")
            ema_dn(1)
            ema_dt(self.clock.t - last_t)
            last_t = self.clock.t
            self.assertAlmostEqual(p.rate(), ema_dn() / ema_dt(), places=12)

    def test_skipped_files_count_without_limit(self):
        p = self.bar(100)
        for outcome in ("tagged", "skipped", "failed", "skipped"):
            self.clock.t += 0.5
            p.update(outcome)
        self.assertAlmostEqual(p.rate(), 2.0)

    def test_with_limit_only_tagged_files_count(self):
        # With --limit the bar counts tagged files toward the limit, and so does the rate.
        p = self.bar(5, count_tagged_only=True)
        for outcome in ("skipped", "tagged", "skipped", "skipped", "tagged"):
            self.clock.t += 1.0
            p.update(outcome)
        # Samples: 1 tagged file in 2 s, then 1 in 3 s (the skipped files' time counts).
        ema = console._EMA
        dn, dt = ema(console.RATE_SMOOTHING), ema(console.RATE_SMOOTHING)
        dn(1); dt(2.0); dn(1); dt(3.0)
        self.assertAlmostEqual(p.rate(), dn() / dt(), places=12)
        self.assertLess(p.rate(), 0.5)  # skipped files slowed the tagged rate


if __name__ == "__main__":
    unittest.main()