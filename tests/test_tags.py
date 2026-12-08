"""Tests for tag cleaning, marker tags and the already-tagged check, including odd tags.

Run from the repo root:  python -m unittest discover -s tests -v
"""
import importlib
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
hs = importlib.import_module("wd-hydrus-tagger.hydrus_safety")
rc = importlib.import_module("wd-hydrus-tagger.resume_check")
main = importlib.import_module("wd-hydrus-tagger.__main__")

MODEL = "WD EVA02 Large Tagger v3"
SVC = "45c6bd1bc6bc0404a5a32346f55c47b81a168fc82f5da0d57056e696d49acf9d"
OTHER = "aa" * 32
ALL = hs.ALL_KNOWN_TAGS_KEY

KAOMOJI = ["^_^", ">_<", "o_o", "0_0", "(o)_(o)", "+_+", "=_=", "|_|", "||_||", "<|>_<|>", "@_@", "x_x", "u_u", "3_3", "6_9"]
NO_UNDERSCORE_KAOMOJI = [":3", ":d", ";d", ":o", ";)", "\\(^o^)/", ":>="]

ODD = KAOMOJI + NO_UNDERSCORE_KAOMOJI + [
    "re:zero", ":d", "artist:foo", ":lead", "trail:", ":", "::", "gumi_(vocaloid)", "gumi (vocaloid)",
    "a/b", "a\\b", 'say_"hi"', "it's_a_tag", "日本語_タグ", "👍_ok", "_leading", "trailing_", "dou__ble", "_",
    "", "   ", "long_hair", "long hair", "x" * 5000, "rem_(re:zero)", "a_b:c_d", "tab\there", None, 5,
]


def meta(**by_service):
    """Fake Hydrus metadata: by_service maps service key -> {status: [tags]}."""
    return {"tags": {k: {"storage_tags": v} for k, v in by_service.items()}}


class SanitizeTests(unittest.TestCase):
    def test_no_crash_and_no_empty_tags(self):
        for keep_us in (False, True):
            for keep_ns in (False, True):
                out = hs.sanitize_tags(ODD, keep_namespace=keep_ns, keep_underscores=keep_us)
                self.assertTrue(all(isinstance(t, str) and t and t == t.strip() for t in out), out)
                self.assertEqual(len(out), len(set(out)), "duplicates sent")

    def test_kaomoji_preserved(self):
        out = hs.sanitize_tags(KAOMOJI + NO_UNDERSCORE_KAOMOJI)
        for k in KAOMOJI:
            self.assertIn(k, out)
        for k in NO_UNDERSCORE_KAOMOJI:
            self.assertIn(k if k.startswith(":") or ":" not in k else ":" + k, out)

    def test_underscores_become_spaces(self):
        out = hs.sanitize_tags(["long_hair", "_leading", "trailing_", "dou__ble", "_", "日本語_タグ", "gumi_(vocaloid)"])
        self.assertEqual(out, ["long hair", "leading", "trailing", "dou ble", "日本語 タグ", "gumi (vocaloid)"])

    def test_keep_underscores_matches_old_behaviour(self):
        self.assertEqual(hs.sanitize_tags(["long_hair", "_", "a__b"], keep_underscores=True), ["long_hair", "_", "a__b"])

    def test_duplicates_after_replacement(self):
        self.assertEqual(hs.sanitize_tags(["long_hair", "long hair", "long_hair"]), ["long hair"])

    def test_colon_tags_get_no_bogus_namespace(self):
        out = hs.sanitize_tags(["re:zero", "artist:foo", "rem_(re:zero)", "trail:", ":d", ":3"])
        # Tags with a colon inside get a leading ':' so Hydrus stores them whole (unnamespaced)
        self.assertEqual(out, [":re:zero", ":artist:foo", ":rem (re:zero)", ":trail:", ":d", ":3"])

    def test_own_namespaced_tags_kept(self):
        self.assertEqual(hs.sanitize_tags(["rating:explicit"], keep_namespace=True), ["rating:explicit"])

    def test_very_long_tag_untouched(self):
        self.assertEqual(hs.sanitize_tags(["x" * 5000]), ["x" * 5000])


class MarkerTests(unittest.TestCase):
    def test_marker_texts(self):
        self.assertEqual(hs.marker_tag(MODEL), "tagger:WD EVA02 Large Tagger v3 (ai generated tags)")
        self.assertEqual(hs.marker_tag(MODEL, True), "tagger:ratings only WD EVA02 Large Tagger v3 (ai generated tags)")
        self.assertEqual(hs.marker_tag(MODEL, False, "legacy"), "WD EVA02 Large Tagger v3 ai generated tags")
        self.assertEqual(hs.marker_tag(MODEL, True, "legacy"), "ratings only WD EVA02 Large Tagger v3 ai generated tags")

    def test_unknown_style_refused(self):
        with self.assertRaises(ValueError):
            hs.marker_tag(MODEL, False, "nope")

    def test_odd_model_names(self):
        for name in ["wd-eva02-large-tagger-v3", "model.v2_x", "WD v1.4 ViT v2", "日本語 model", "a:b", " padded "]:
            for style in hs.MARKER_STYLES:
                for ro in (False, True):
                    tag = hs.marker_tag(name, ro, style)
                    self.assertTrue(tag and tag == tag.strip())
                    self.assertIn(hs.normalize_marker(tag), hs.marker_match_set(name))
        self.assertEqual(len(hs.marker_match_set("wd-eva02-large-tagger-v3")), 4)

    def test_search_terms_cover_all_four(self):
        terms = hs.marker_search_terms(MODEL)
        self.assertEqual(len(terms), 4)
        self.assertIn("tagger:WD EVA02 Large Tagger v3 (ai generated tags)", terms)
        self.assertIn("ratings only WD EVA02 Large Tagger v3 ai generated tags", terms)


class BuildTagsTests(unittest.TestCase):
    INFO = {"modelname": MODEL, "ratingsflag": True}

    def run_build(self, **kw):
        scores = {t: 0.9 - i * 0.001 for i, t in enumerate(["long_hair", "^_^", ":d", "re:zero", "_", "gumi_(vocaloid)", "long hair"])}
        return main.build_tags(self.INFO, {"general": 0.1, "explicit": 0.8}, scores, 0.35, 150, False, **kw)

    def test_default_is_spaces_and_tagger_marker(self):
        rating, content, final = self.run_build()
        self.assertEqual(rating, "explicit")
        self.assertEqual(content, ["long hair", "^_^", ":d", ":re:zero", "gumi (vocaloid)"])
        self.assertEqual(final[-2:], ["rating:explicit", "tagger:WD EVA02 Large Tagger v3 (ai generated tags)"])

    def test_legacy_keep_underscores_matches_old_tool(self):
        _, content, final = self.run_build(keep_underscores=True, marker_style="legacy")
        self.assertEqual(content, ["long_hair", "^_^", ":d", ":re:zero", "_", "gumi_(vocaloid)", "long hair"])
        self.assertEqual(final[-1], "WD EVA02 Large Tagger v3 ai generated tags")

    def test_ratings_only_marker(self):
        _, _, final = main.build_tags(self.INFO, {"explicit": 1.0}, {}, 0.35, 150, True)
        self.assertEqual(final, ["rating:explicit", "tagger:ratings only WD EVA02 Large Tagger v3 (ai generated tags)"])


class AlreadyTaggedTests(unittest.TestCase):
    def check(self, m, model=MODEL):
        return hs.has_current_marker(m, hs.marker_match_set(model), SVC)

    def test_old_marker_current(self):
        self.assertTrue(self.check(meta(**{SVC: {"0": ["wd eva02 large tagger v3 ai generated tags"]}})))

    def test_new_marker_current(self):
        self.assertTrue(self.check(meta(**{SVC: {"0": ["tagger:wd eva02 large tagger v3 (ai generated tags)"]}})))

    def test_ratings_only_variants(self):
        self.assertTrue(self.check(meta(**{SVC: {"0": ["ratings only wd eva02 large tagger v3 ai generated tags"]}})))
        self.assertTrue(self.check(meta(**{SVC: {"0": ["tagger:ratings only wd eva02 large tagger v3 (ai generated tags)"]}})))

    def test_uppercase_hyphen_underscore_variants(self):
        self.assertTrue(self.check(meta(**{SVC: {"0": ["WD_EVA02_Large_Tagger_v3 AI Generated Tags"]}})))
        self.assertTrue(self.check(meta(**{SVC: {"0": ["tagger:wd-eva02-large-tagger-v3 (ai generated tags)"]}}), "wd-eva02-large-tagger-v3"))

    def test_deleted_only_does_not_count(self):
        self.assertFalse(self.check(meta(**{SVC: {"2": ["wd eva02 large tagger v3 ai generated tags"], "0": ["1girl"]}, ALL: {"2": ["tagger:wd eva02 large tagger v3 (ai generated tags)"]}})))

    def test_marker_on_other_service_does_not_count(self):
        self.assertFalse(self.check(meta(**{OTHER: {"0": ["wd eva02 large tagger v3 ai generated tags"]}})))

    def test_marker_only_in_all_known_tags_counts(self):
        self.assertTrue(self.check(meta(**{ALL: {"0": ["tagger:wd eva02 large tagger v3 (ai generated tags)"]}})))

    def test_other_model_does_not_count(self):
        self.assertFalse(self.check(meta(**{SVC: {"0": ["wd v1.4 vit v2 tagger ai generated tags"]}})))

    def test_odd_metadata_never_crashes(self):
        for m in (None, {}, {"tags": None}, {"tags": {SVC: None}}, {"tags": {SVC: {"storage_tags": None}}},
                  {"tags": {SVC: {"storage_tags": {"0": None}}}}, {"tags": {SVC: {"storage_tags": {"0": [None, 5, ":)", "^_^", "日本語"]}}}}, "x"):
            self.assertFalse(self.check(m))


class ResumeHeaderTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        self.tmp.write("1girl\n")
        self.tmp.close()

    def tearDown(self):
        os.unlink(self.tmp.name)

    def make(self, **kw):
        return rc.run_settings("m", self.tmp.name, True, False, "svc", 0.35, 150, True, **kw)

    def test_header_has_new_settings(self):
        h = self.make(keep_underscores=True, marker_style="legacy")
        self.assertEqual((h["keep_underscores"], h["marker_style"]), (True, "legacy"))

    def test_change_is_reported_softly(self):
        hard, soft = rc.compare(self.make(), self.make(marker_style="legacy"))
        self.assertEqual((hard, [s[0] for s in soft]), ([], ["marker style"]))
        hard, soft = rc.compare(self.make(), self.make(keep_underscores=True))
        self.assertEqual((hard, [s[0] for s in soft]), ([], ["keep underscores"]))

    def test_same_settings_no_difference(self):
        self.assertEqual(rc.compare(self.make(), self.make()), ([], []))

    def test_old_log_without_fields_is_treated_as_legacy(self):
        old = self.make()
        del old["keep_underscores"], old["marker_style"]
        hard, soft = rc.compare(old, self.make())
        self.assertEqual(sorted(s[0] for s in soft), ["keep underscores", "marker style"])
        self.assertEqual(rc.compare(old, self.make(keep_underscores=True, marker_style="legacy")), ([], []))
        rc.soft_message(soft)


if __name__ == "__main__":
    unittest.main()
