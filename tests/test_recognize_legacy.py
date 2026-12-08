import os, sys, tempfile, unittest, importlib
from unittest import mock
from click.testing import CliRunner

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
hs = importlib.import_module("wd-hydrus-tagger.hydrus_safety")
rc = importlib.import_module("wd-hydrus-tagger.resume_check")
main = importlib.import_module("wd-hydrus-tagger.__main__")

MODEL = "WD EVA02 Large Tagger v3"
SVC = "a1" * 32
ALL = hs.ALL_KNOWN_TAGS_KEY
H = "b" * 64
OLD = "wd eva02 large tagger v3 ai generated tags"
OLD_RO = "ratings only wd eva02 large tagger v3 ai generated tags"
NEW = "tagger:wd eva02 large tagger v3 (ai generated tags)"
NEW_RO = "tagger:ratings only wd eva02 large tagger v3 (ai generated tags)"


def meta(**by_service):
    return {"tags": {k: {"storage_tags": v} for k, v in by_service.items()}}


class RecognizeLegacyUnitTests(unittest.TestCase):
    def check(self, m, recognize, allow_readd=False):
        return hs.has_current_marker(m, hs.marker_match_set(MODEL, recognize), SVC, include_deleted=not allow_readd)

    def test_default_recognizes_old_markers(self):
        for t in (OLD, OLD_RO, NEW, NEW_RO):
            self.assertTrue(self.check(meta(**{SVC: {"0": [t]}}), True), t)
        self.assertEqual(len(hs.marker_match_set(MODEL)), 4)

    def test_false_ignores_old_current_and_deleted_but_counts_new(self):
        for allow in (False, True):
            for status in ("0", "2"):
                for svc in (SVC, ALL):
                    self.assertFalse(self.check(meta(**{svc: {status: [OLD]}}), False, allow), (allow, status, svc))
                    self.assertFalse(self.check(meta(**{svc: {status: [OLD_RO]}}), False, allow))
                    expected = not (allow and status == "2")  # deleted new marker counts only if deleted tags are not being re-added`n                    self.assertEqual(self.check(meta(**{svc: {status: [NEW]}}), False, allow), expected, (allow, status, svc))
        self.assertEqual(len(hs.marker_match_set(MODEL, False)), 2)

    def test_search_terms(self):
        on = hs.marker_search_terms(MODEL, True)
        off = hs.marker_search_terms(MODEL, False)
        self.assertEqual(len(on), 4)
        self.assertEqual(len(off), 2)
        self.assertTrue(all(t.startswith("tagger:") for t in off))
        self.assertTrue(any(t == "WD EVA02 Large Tagger v3 ai generated tags" for t in on))


class FakeIntegrator:
    def get_providers(self):
        return ["CPUExecutionProvider"]
    def prepare(self, image):
        return image

    def predict(self, image):
        return self.interrogate(image)

    def interrogate(self, image):
        return {"explicit": 0.9}, {"1girl": 0.9}


class SettingsAndCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(); self.old = os.getcwd(); os.chdir(self.tmp)
        import io
        from PIL import Image
        buf = io.BytesIO(); Image.new("RGB", (8, 8), "white").save(buf, "PNG"); self.png = buf.getvalue()
        self.client = mock.MagicMock()
        self.client.get_file.return_value = mock.Mock(content=self.png)
        self.patches = [mock.patch.object(main, "connect", return_value=(self.client, (SVC, "ai_tagger", 5))),
                        mock.patch.object(main, "load_model", return_value=({"modelname": MODEL, "ratingsflag": True}, FakeIntegrator()))]
        for p in self.patches: p.start()
        with open("h.txt", "w") as f: f.write(H + "\n")

    def tearDown(self):
        for p in self.patches: p.stop()
        os.chdir(self.old)

    def set_marker(self, status, tag):
        self.client.get_file_metadata.return_value = {"metadata": [dict(hash=H, file_id=1, ext=".png", **meta(**{SVC: {status: [tag]}}))]}

    def invoke(self, extra):
        r = CliRunner().invoke(main.cli, ["run", "h.txt", "--token", "x", "--mode", "hashes", "--dry-run", "--skip-tagged", "--skip-resume"] + extra, catch_exceptions=False)
        self.assertEqual(r.exit_code, 0, r.output)
        self.client.add_tags.assert_not_called()
        return r.output

    def test_default_skips_old_marker_file(self):
        self.set_marker("0", OLD)
        self.assertIn("0 would be tagged, 1 skipped", self.invoke([]))

    def test_no_recognize_redoes_old_marker_file(self):
        self.set_marker("0", OLD)
        self.assertIn("1 would be tagged, 0 skipped", self.invoke(["--no-recognize-legacy-marker"]))

    def test_no_recognize_still_skips_new_marker_file(self):
        self.set_marker("0", NEW)
        self.assertIn("0 would be tagged, 1 skipped", self.invoke(["--no-recognize-legacy-marker"]))

    def test_deleted_old_marker_counts_only_when_recognized_and_not_readding(self):
        self.set_marker("2", OLD)
        self.assertIn("0 would be tagged, 1 skipped", self.invoke([]))
        self.assertIn("1 would be tagged, 0 skipped", self.invoke(["--no-recognize-legacy-marker"]))
        self.assertIn("1 would be tagged, 0 skipped", self.invoke(["--allow-readding-deleted-tags"]))

    def test_legacy_style_plus_no_recognize_keeps_recognizing_and_warns(self):
        self.set_marker("0", OLD)
        out = self.invoke(["--marker-style", "legacy", "--no-recognize-legacy-marker"])
        self.assertIn("0 would be tagged, 1 skipped", out)
        self.assertEqual(out.count("recognize_legacy_marker is off"), 1)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False); self.f.write("1girl\n"); self.f.close()

    def tearDown(self):
        os.unlink(self.f.name)

    def make(self, **kw):
        return rc.run_settings("m", self.f.name, True, False, "svc", 0.35, 150, True, **kw)

    def test_header(self):
        self.assertTrue(self.make()["recognize_legacy_marker"])
        hard, soft = rc.compare(self.make(), self.make(recognize_legacy_marker=False))
        self.assertEqual((hard, [s[0] for s in soft]), ([], ["recognize legacy marker"]))
        old = self.make(); del old["recognize_legacy_marker"]
        self.assertEqual(rc.compare(old, self.make()), ([], []))


if __name__ == "__main__":
    unittest.main()
