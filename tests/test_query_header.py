"""Tests for the startup 'Queries:' block."""
import os, sys, unittest, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
console = importlib.import_module("wd-hydrus-tagger.console")


def plain(lines):
    return [f"{label:<8} {text}" for label, text in lines]


class QueryHeaderTests(unittest.TestCase):
    def setUp(self):
        self.saved = console.force_color
        console.force_color = False

    def tearDown(self):
        console.force_color = self.saved

    def test_each_query_on_its_own_line_with_added_terms_marked(self):
        user = ["system:filetype is video", "system:import time: before 2020-01-01"]
        added = ["system:filetype is not flash", "-wd eva02 large tagger v3 ai generated tags"]
        self.assertEqual(plain(console.query_lines(user, added)), [
            "Queries: system:filetype is video",
            "         system:import time: before 2020-01-01",
            "         system:filetype is not flash (added)",
            "         -wd eva02 large tagger v3 ai generated tags (added)",
        ])

    def test_long_lists_and_long_terms_are_cut(self):
        out = plain(console.query_lines([f"tag{i}" for i in range(20)]))
        self.assertEqual(len(out), 13)
        self.assertEqual(out[-1].strip(), "... and 8 more")
        out = plain(console.query_lines(["x" * 300]))
        self.assertTrue(out[0].endswith("..."))
        self.assertLess(len(out[0]), 120)

    def test_hashes_are_never_shown(self):
        # hashes-mode runs never call query_lines; with no search terms nothing is produced
        self.assertEqual(console.query_lines([], []), [])
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wd-hydrus-tagger", "__main__.py"), encoding="utf-8").read()
        self.assertIn("if tags_mode and not state.get(\"queries_shown\"):", src)

    def test_colour_follows_console_rules(self):
        console.force_color = True
        line = console.highlight("Queries: " + "abc", console.BLUE)
        self.assertIn("\x1b[94m", line)
        console.force_color = False
        self.assertNotIn("\x1b[", console.highlight("Queries: abc", console.BLUE))


if __name__ == "__main__":
    unittest.main()
