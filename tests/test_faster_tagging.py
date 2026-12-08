"""Tests for the faster tagging loop: files prepared ahead in the background,
frames read in one pass, the faster score step and the graphics card memory limit.

Run from the repo root:  python -m unittest discover -s tests -v
"""
import importlib
import io
import os
import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import click
import numpy as np
import pandas as pd
from click.testing import CliRunner
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
prefetch = importlib.import_module("wd-hydrus-tagger.prefetch")
frames = importlib.import_module("wd-hydrus-tagger.frames")
interrogate = importlib.import_module("wd-hydrus-tagger.interrogate")
main = importlib.import_module("wd-hydrus-tagger.__main__")
hydrus_api = importlib.import_module("hydrus_api")
import imageio.v3 as iio

SVC = "a1" * 32
MODEL = "WD EVA02 Large Tagger v3"


class PrefetcherTests(unittest.TestCase):
    def test_results_come_back_in_order(self):
        items = list(range(40))
        rng = random.Random(1)
        delays = {i: rng.random() * 0.01 for i in items}

        def work(i):
            time.sleep(delays[i])
            return i * 10

        with prefetch.OrderedPrefetcher(items, work, workers=4, ahead=3) as p:
            got = list(p)
        self.assertEqual(got, [(i, i * 10) for i in items])

    def test_never_works_more_than_ahead(self):
        lock = threading.Lock()
        started = []
        handed = [0]
        worst = [0]

        def work(i):
            with lock:
                started.append(i)
                worst[0] = max(worst[0], i - handed[0])
            time.sleep(0.002)
            return i

        with prefetch.OrderedPrefetcher(range(30), work, workers=3, ahead=2) as p:
            for i, _ in p:
                with lock:
                    handed[0] = i + 1
                time.sleep(0.005)
        # While item i is in use, at most items up to i + 2 have been started.
        self.assertLessEqual(worst[0], 2)
        self.assertEqual(sorted(started), list(range(30)))

    def test_error_is_raised_at_its_turn(self):
        def work(i):
            if i == 5:
                raise ValueError("boom")
            return i

        seen = []
        with self.assertRaises(ValueError), prefetch.OrderedPrefetcher(range(10), work, workers=3, ahead=3) as p:
            for i, _ in p:
                seen.append(i)
        self.assertEqual(seen, [0, 1, 2, 3, 4])

    def test_close_stops_early(self):
        calls = []

        def work(i):
            calls.append(i)
            return i

        with prefetch.OrderedPrefetcher(range(1000), work, workers=2, ahead=2) as p:
            for i, _ in p:
                if i == 3:
                    break
        time.sleep(0.05)
        self.assertLess(len(calls), 10)


class ScoresTests(unittest.TestCase):
    def pandas_version(self, names, scores, ratingsflag, numberofratings):
        # The pandas code this replaces, kept here to compare against.
        table = pd.DataFrame({"name": names})
        tags = table[:][['name']]
        tags['confidents'] = scores
        if ratingsflag:
            return dict(tags[:numberofratings].values), dict(tags[numberofratings:].values)
        return None, dict(tags.values)

    def test_same_as_pandas(self):
        names = ["general", "sensitive", "questionable", "explicit", "nan", "none", "NULL", "", "1girl",
                 ":d", "re:zero", "long_hair", "日本語"] + [f"tag_{i}" for i in range(2000)]
        rng = np.random.default_rng(0)
        for _ in range(5):
            scores = rng.random(len(names), dtype=np.float32)
            for flag, n in ((True, 4), (False, 0)):
                expected = self.pandas_version(names, scores, flag, n)
                got = interrogate.scores_by_name(names, scores, flag, n)
                self.assertEqual(got, expected)
                for a, b in zip(got, expected):
                    if a is not None:
                        self.assertEqual(list(a), list(b))  # same order
                        self.assertTrue(all(type(v) is type(w) for v, w in zip(a.values(), b.values())))

    def test_wrong_length_is_an_error(self):
        with self.assertRaises(ValueError):
            interrogate.scores_by_name(["a", "b"], np.zeros(3, dtype=np.float32), False, 0)


def make_video(n_frames=40, ext=".mp4", codec="mpeg4"):
    rng = np.random.default_rng(3)
    clip = rng.integers(0, 255, (n_frames, 64, 96, 3), dtype=np.uint8)
    for i in range(n_frames):
        clip[i, :8, :8] = i * 6  # every frame is different
    return iio.imwrite("<bytes>", clip, extension=ext, plugin="pyav", codec=codec, fps=24)


class FrameTests(unittest.TestCase):
    def test_sample_indexes_unchanged(self):
        for n in list(range(50)) + [100, 315, 601, 1318, 2673, 99999]:
            if n >= 7:
                old = np.round(np.linspace(0, n, 7)[1:-1])
            else:
                old = [np.round(n / 2)]
            self.assertTrue(np.array_equal(np.asarray(frames.sample_indexes(n)), np.asarray(old)), n)

    def check_same_as_one_at_a_time(self, data, ext, n_frames):
        indexes = frames.sample_indexes(n_frames)
        got = list(frames.read_frames(data, ext, indexes))
        self.assertEqual([g[0] for g in got], list(indexes))
        for index, frame, error in got:
            expected, _ = frames.read_frame(data, ext, index)
            self.assertIsNone(error)
            self.assertTrue(np.array_equal(frame, expected), index)

    def test_one_pass_matches_one_at_a_time_mp4(self):
        self.check_same_as_one_at_a_time(make_video(40), ".mp4", 40)

    def test_one_pass_matches_one_at_a_time_short(self):
        self.check_same_as_one_at_a_time(make_video(5), ".mp4", 5)

    def test_one_pass_matches_one_at_a_time_gif(self):
        rng = np.random.default_rng(4)
        clip = rng.integers(0, 255, (12, 32, 32, 3), dtype=np.uint8)
        data = iio.imwrite("<bytes>", clip, extension=".gif")
        self.check_same_as_one_at_a_time(data, ".gif", 12)

    def test_unreadable_file_gives_errors_not_exceptions(self):
        got = list(frames.read_frames(b"not a video at all", ".webm", [1, 2, 3]))
        self.assertEqual([g[0] for g in got], [1, 2, 3])
        self.assertTrue(all(frame is None and error is not None for _, frame, error in got))


class FakeIntegrator:
    def prepare(self, image):
        # Scores depend on the picture, so a mix-up between files would show.
        return int(np.asarray(image)[0, 0, 0])

    def predict(self, value):
        return {"general": 0.5, "explicit": value / 255}, {f"color_{value}": 0.9, "1girl": 0.8}


def png(value):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (value, value, value)).save(buf, "PNG")
    return buf.getvalue()


class BatchOrderTests(unittest.TestCase):
    """Run the real batch command with a fake Hydrus where files arrive at random speeds."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.old = os.getcwd()
        os.chdir(self.tmp)  # no config.yaml here, no touching local/
        self.hashes = [f"{i:02x}" * 32 for i in range(1, 25)]
        self.value = {h: i * 10 for i, h in enumerate(self.hashes)}
        rng = random.Random(7)
        self.delay = {h: rng.random() * 0.02 for h in self.hashes}
        self.fail_at = None
        self.client = mock.MagicMock()
        self.client.get_file_metadata.side_effect = self.metadata
        self.client.get_file.side_effect = self.get_file
        self.patches = [
            mock.patch.object(main, "connect", return_value=(self.client, (SVC, "ai_tagger", 5))),
            mock.patch.object(main, "load_model", return_value=({"modelname": MODEL, "ratingsflag": True}, FakeIntegrator())),
        ]
        for p in self.patches:
            p.start()
        with open("h.txt", "w") as f:
            f.write("\n".join(self.hashes) + "\n")

    def tearDown(self):
        for p in self.patches:
            p.stop()
        os.chdir(self.old)

    def metadata(self, hashes, **kwargs):
        h = hashes[0]
        if h == self.fail_at:
            raise hydrus_api.ConnectionError("Hydrus went away")
        time.sleep(self.delay[h])
        ext = ".swf" if h == self.hashes[3] else ".png"
        return {"metadata": [{"hash": h, "file_id": 1, "ext": ext}]}

    def get_file(self, h):
        time.sleep(self.delay[h])
        if h == self.hashes[6]:
            return mock.Mock(content=b"broken")
        return mock.Mock(content=png(self.value[h]))

    def run_cli(self, *extra):
        return CliRunner().invoke(main.cli, ["run", "h.txt", "--token", "x", "--mode", "hashes", *extra],
                                  catch_exceptions=False)

    def log_lines(self, name):
        with open(name) as f:
            return [line.rstrip("\n").split("\t") for line in f if line[:2] in {h[:2] for h in self.hashes}]

    def test_dry_run_log_stays_in_input_order(self):
        r = self.run_cli("--dry-run")
        self.assertEqual(r.exit_code, 0, r.output)
        lines = self.log_lines("dryrun.log")
        self.assertEqual([line[0] for line in lines], self.hashes)
        self.assertEqual(lines[3][1], "unsupported format .swf")
        self.assertTrue(lines[6][1].startswith("unsupported file:"))
        for h, line in zip(self.hashes, lines):
            if line[1] == "DRY RUN":
                self.assertIn(f"color {self.value[h]}", line[2])
        self.client.add_tags.assert_not_called()

    def test_writes_happen_in_input_order(self):
        r = self.run_cli()
        self.assertEqual(r.exit_code, 0, r.output)
        written = [c.kwargs["hashes"][0] for c in self.client.add_tags.call_args_list]
        self.assertEqual(written, [h for i, h in enumerate(self.hashes) if i not in (3, 6)])
        for c in self.client.add_tags.call_args_list:
            h = c.kwargs["hashes"][0]
            self.assertIn(f"color {self.value[h]}", c.kwargs["service_keys_to_tags"][SVC])
        self.assertEqual([line[0] for line in self.log_lines("session.log")], self.hashes)

    def test_lost_connection_stops_after_the_files_before_it(self):
        self.fail_at = self.hashes[10]
        r = CliRunner().invoke(main.cli, ["run", "h.txt", "--token", "x", "--mode", "hashes"])
        self.assertNotEqual(r.exit_code, 0)
        self.assertIn("Lost contact with Hydrus", r.output)
        self.assertEqual([line[0] for line in self.log_lines("session.log")], self.hashes[:10])
        self.assertEqual(len(self.client.add_tags.call_args_list), 8)

    def test_limit_stops_in_order(self):
        r = self.run_cli("--dry-run", "--limit", "5")
        self.assertEqual(r.exit_code, 0, r.output)
        lines = self.log_lines("dryrun.log")
        # Skipped files don't count toward the limit: the 4th file (.swf) is skipped.
        self.assertEqual([line[0] for line in lines], self.hashes[:6])
        self.assertEqual(sum(1 for line in lines if line[1] == "DRY RUN"), 5)


class GpuMemoryLimitTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(main.to_gpu_memory_limit(None), 0)
        self.assertEqual(main.to_gpu_memory_limit("none"), 0)
        self.assertEqual(main.to_gpu_memory_limit(0), 0)
        self.assertEqual(main.to_gpu_memory_limit("2.5"), 2.5)
        self.assertEqual(main.to_gpu_memory_limit(4), 4.0)
        with self.assertRaises(click.UsageError):
            main.to_gpu_memory_limit(-1)
        with self.assertRaises(click.UsageError):
            main.to_gpu_memory_limit("lots")

    def test_cuda_options(self):
        self.assertEqual(interrogate.cuda_options(0), {"arena_extend_strategy": "kSameAsRequested"})
        self.assertEqual(interrogate.cuda_options(4),
                         {"arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": str(4 * 1024 ** 3)})
        self.assertEqual(interrogate.cuda_options(1.5)["gpu_mem_limit"], str(int(1.5 * 1024 ** 3)))

    def test_default_and_flag_reach_the_model(self):
        self.assertEqual(main.common_settings({}, None, None, None, None)["gpu_memory_limit"], main.DEFAULT_GPU_MEMORY_LIMIT)
        self.assertEqual(main.common_settings({"gpu_memory_limit": 6}, None, None, None, None)["gpu_memory_limit"], 6)
        self.assertEqual(main.common_settings({"gpu_memory_limit": 6}, None, None, None, None, gpu_memory_limit=2)["gpu_memory_limit"], 2)

    def test_not_part_of_resume_settings(self):
        rc = importlib.import_module("wd-hydrus-tagger.resume_check")
        self.assertNotIn("gpu_memory_limit", rc.HARD_FIELDS)
        self.assertNotIn("gpu_memory_limit", rc.SOFT_FIELDS)


class CpuModeAndStopTests(unittest.TestCase):
    def test_cpu_mode_never_passes_gpu_options(self):
        # cpu: true drops the CUDA provider (and with it gpu_memory_limit), so the model runs on the CPU only.
        seen = {}

        class FakeSession:
            def __init__(self, path, providers=None, **kw):
                seen["providers"] = providers

            def get_inputs(self):
                return [type("I", (), {"shape": [1, 448, 448, 3]})()]

        fake_ort = mock.MagicMock(__version__="0")
        fake_ort.InferenceSession = FakeSession
        tagger = interrogate.WaifuDiffusionInterrogator.__new__(interrogate.WaifuDiffusionInterrogator)
        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), \
                mock.patch.object(interrogate.onnx_loader, "is_installed", return_value=True), \
                mock.patch.object(tagger, "findpaths", return_value=(Path("model.onnx"), Path("tags.csv")), create=True), \
                mock.patch.object(interrogate.pd, "read_csv", return_value=pd.DataFrame({"name": ["a"]})), \
                mock.patch.object(interrogate, "check_input_layout", return_value=None):
            tagger.load(cpu=True, gpu_memory_limit=8)
            self.assertEqual(seen["providers"], ["CPUExecutionProvider"])
            tagger.load(cpu=False, gpu_memory_limit=8)
            self.assertEqual(seen["providers"][0][0], "CUDAExecutionProvider")

    def test_stop_while_waiting_for_a_slow_file_returns_at_once(self):
        # Ctrl+C while the main loop waits for the next prepared file: leaving the with block stops the
        # prefetcher, and the background threads are daemons, so a slow download/decode can't hold up exit.
        release = threading.Event()

        def slow(i):
            release.wait(30)
            return i

        p = prefetch.OrderedPrefetcher(range(10), slow, workers=2, ahead=3)
        self.assertTrue(all(t.daemon for t in p._threads))
        started = time.monotonic()
        try:
            with p:
                raise KeyboardInterrupt
        except KeyboardInterrupt:
            pass
        self.assertLess(time.monotonic() - started, 2)
        release.set()
        for t in p._threads:
            t.join(5)
            self.assertFalse(t.is_alive())

if __name__ == "__main__":
    unittest.main()
