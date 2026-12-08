import io, os, sys, tempfile, unittest, importlib
from unittest import mock
import click
from click.testing import CliRunner
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
hs = importlib.import_module("wd-hydrus-tagger.hydrus_safety")
rc = importlib.import_module("wd-hydrus-tagger.resume_check")
main = importlib.import_module("wd-hydrus-tagger.__main__")

MODEL = "WD EVA02 Large Tagger v3"
SVC = "a1" * 32
ALL = hs.ALL_KNOWN_TAGS_KEY
H = "b" * 64
OLD = "wd eva02 large tagger v3 ai generated tags"
NEW = "tagger:wd eva02 large tagger v3 (ai generated tags)"


def meta(**by_service):
    return {"tags": {k: {"storage_tags": v} for k, v in by_service.items()}}


class DeletedMarkerSkipTests(unittest.TestCase):
    def check(self, m, allow):
        return hs.has_current_marker(m, hs.marker_match_set(MODEL), SVC, include_deleted=not allow)

    def cases(self):
        return {
            "current on target": meta(**{SVC: {"0": [OLD]}}),
            "deleted-only on target": meta(**{SVC: {"2": [OLD]}}),
            "deleted-only new marker on target": meta(**{SVC: {"2": [NEW]}}),
            "current on all known": meta(**{ALL: {"0": [NEW]}}),
            "deleted-only on all known": meta(**{ALL: {"2": [NEW]}}),
            "none": meta(**{SVC: {"0": ["1girl"], "2": ["2girls"]}}),
        }

    def test_default_off_deleted_marker_counts_as_done(self):
        c = self.cases()
        for name in ("current on target", "deleted-only on target", "deleted-only new marker on target",
                     "current on all known", "deleted-only on all known"):
            self.assertTrue(self.check(c[name], allow=False), name)
        self.assertFalse(self.check(c["none"], allow=False))

    def test_on_only_current_marker_counts(self):
        c = self.cases()
        self.assertTrue(self.check(c["current on target"], allow=True))
        self.assertTrue(self.check(c["current on all known"], allow=True))
        for name in ("deleted-only on target", "deleted-only new marker on target", "deleted-only on all known", "none"):
            self.assertFalse(self.check(c[name], allow=True), name)

    def test_pending_and_petitioned_do_not_count(self):
        for st in ("1", "3"):
            self.assertFalse(self.check(meta(**{SVC: {st: [OLD]}}), allow=False))


class FakeIntegrator:
    def prepare(self, image):
        return image

    def predict(self, image):
        return self.interrogate(image)

    def interrogate(self, image):
        return {"explicit": 0.9}, {"long_hair": 0.95, "1girl": 0.9}


class AddTagsCallSiteTests(unittest.TestCase):
    """Run the real CLI commands against a mock Hydrus client and check the exact
    override_previously_deleted_mappings value passed to every add_tags call."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.old = os.getcwd()
        os.chdir(self.tmp)  # no config.yaml here, no touching local/
        buf = io.BytesIO(); Image.new("RGB", (8, 8), "white").save(buf, "PNG"); self.png = buf.getvalue()
        self.client = mock.MagicMock()
        self.client.get_file.return_value = mock.Mock(content=self.png)
        self.client.get_file_metadata.return_value = {"metadata": [{"hash": H, "file_id": 1, "ext": ".png", "tags": {}}]}
        info = {"modelname": MODEL, "ratingsflag": True}
        self.patches = [
            mock.patch.object(main, "connect", return_value=(self.client, (SVC, "ai_tagger", 5))),
            mock.patch.object(main, "load_model", return_value=(info, FakeIntegrator())),
        ]
        for p in self.patches: p.start()

    def tearDown(self):
        for p in self.patches: p.stop()
        os.chdir(self.old)

    def invoke(self, args):
        r = CliRunner().invoke(main.cli, args, catch_exceptions=False)
        self.assertEqual(r.exit_code, 0, r.output)
        return r

    def overrides(self):
        return [c.kwargs["override_previously_deleted_mappings"] for c in self.client.add_tags.call_args_list]

    def test_single_file_command_both_modes(self):
        self.invoke(["evaluate-api", H, "--token", "x"])
        self.assertEqual(self.overrides(), [False])
        self.client.add_tags.reset_mock()
        self.invoke(["evaluate-api", H, "--token", "x", "--allow-readding-deleted-tags"])
        self.assertEqual(self.overrides(), [True])
        self.client.add_tags.reset_mock()
        self.invoke(["evaluate-api", H, "--token", "x", "--no-allow-readding-deleted-tags"])
        self.assertEqual(self.overrides(), [False])

    def test_batch_command_both_modes(self):
        with open("h.txt", "w") as f: f.write(H + "\n")
        self.invoke(["run", "h.txt", "--token", "x", "--mode", "hashes"])
        self.assertEqual(self.overrides(), [False])
        self.client.add_tags.reset_mock()
        self.invoke(["run", "h.txt", "--token", "x", "--mode", "hashes", "--skip-resume", "--allow-readding-deleted-tags"])
        self.assertEqual(self.overrides(), [True])

    def test_batch_dry_run_never_calls_add_tags(self):
        with open("h.txt", "w") as f: f.write(H + "\n")
        for extra in ([], ["--allow-readding-deleted-tags"]):
            self.client.add_tags.reset_mock()
            self.invoke(["run", "h.txt", "--token", "x", "--mode", "hashes", "--dry-run"] + extra)
            self.client.add_tags.assert_not_called()

    def test_batch_skip_deleted_marker_default_vs_on(self):
        with open("h.txt", "w") as f: f.write(H + "\n")
        self.client.get_file_metadata.return_value = {"metadata": [dict(hash=H, file_id=1, ext=".png", **meta(**{SVC: {"2": [OLD]}}))]}
        r = self.invoke(["run", "h.txt", "--token", "x", "--mode", "hashes", "--dry-run", "--skip-tagged", "--skip-resume"])
        self.assertIn("0 would be tagged, 1 skipped", r.output)
        r = self.invoke(["run", "h.txt", "--token", "x", "--mode", "hashes", "--dry-run", "--skip-tagged", "--skip-resume", "--allow-readding-deleted-tags"])
        self.assertIn("1 would be tagged, 0 skipped", r.output)
        self.client.add_tags.assert_not_called()


class ResumeSettingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False); self.tmp.write("1girl\n"); self.tmp.close()

    def tearDown(self):
        os.unlink(self.tmp.name)

    def make(self, **kw):
        return rc.run_settings("m", self.tmp.name, True, False, "svc", 0.35, 150, True, **kw)

    def test_header_and_warning(self):
        self.assertFalse(self.make()["allow_readding_deleted_tags"])
        hard, soft = rc.compare(self.make(), self.make(allow_readding_deleted_tags=True))
        self.assertEqual((hard, [s[0] for s in soft]), ([], ["allow re-adding deleted tags"]))
        old = self.make(); del old["allow_readding_deleted_tags"]
        self.assertEqual(rc.compare(old, self.make()), ([], []))


if __name__ == "__main__":
    unittest.main()
