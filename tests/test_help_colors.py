"""Tests for the coloured --help (console.ColoredHelpFormatter)."""
import importlib
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
console = importlib.import_module("wd-hydrus-tagger.console")
main = importlib.import_module("wd-hydrus-tagger.__main__")

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def help_text(args=(), width=100):
    with main.cli.make_context("python -m wd-hydrus-tagger", [], terminal_width=width, resilient_parsing=True) as ctx:
        cmd = main.cli
        for a in args:
            cmd = cmd.get_command(ctx, a)
            ctx = cmd.make_context(a, [], parent=ctx, terminal_width=width, resilient_parsing=True)
        return ctx.get_help()


class HelpColorTests(unittest.TestCase):
    def setUp(self):
        self.saved = console.force_color

    def tearDown(self):
        console.force_color = self.saved

    def test_colours_off_when_not_a_console(self):
        console.force_color = False
        for args in ((), ("run",), ("evaluate",), ("evaluate-api",)):
            self.assertNotIn("\x1b[", help_text(args))

    def test_coloured_help_has_same_text_as_plain(self):
        for width in (60, 80, 100):
            for args in ((), ("run",), ("evaluate",), ("evaluate-api",), ("evaluate-api-batch",)):
                console.force_color = False
                plain = help_text(args, width)
                console.force_color = True
                colored = help_text(args, width)
                self.assertIn("\x1b[", colored)
                self.assertEqual(ANSI.sub("", colored), plain)

    def test_colour_mapping(self):
        console.force_color = True
        run = help_text(("run",))
        self.assertIn(console.YELLOW + "Usage:" + console.RESET, run)
        self.assertIn(console.BOLD + "python -m wd-hydrus-tagger run" + console.RESET, run)
        self.assertIn(console.BOLD_YELLOW + "[OPTIONS]" + console.RESET, run)
        self.assertIn(console.BOLD_YELLOW + "[INPUT]" + console.RESET, run)
        self.assertIn(console.BLUE + "Options:" + console.RESET, run)
        self.assertIn(console.CYAN + "--model" + console.RESET + " " + console.BOLD_YELLOW + "TEXT" + console.RESET, run)
        self.assertIn(console.CYAN + "--mode" + console.RESET + " " + console.BOLD_YELLOW + "[auto|tags|hashes]" + console.RESET, run)
        self.assertIn(console.BOLD_GREEN + "-h" + console.RESET + ", " + console.CYAN + "--help" + console.RESET, run)
        self.assertIn(console.DIM + "[config: mode, default auto]" + console.RESET, run)
        # Flags mentioned in descriptions stay plain.
        self.assertIn("Same as --mode tags", run)

        group = help_text(())
        self.assertIn(console.BLUE + "Commands:" + console.RESET, group)
        self.assertIn(console.CYAN + "evaluate" + console.RESET, group)
        self.assertIn(console.BOLD_YELLOW + "COMMAND" + console.RESET, group)

    def test_config_hint_split_across_lines_is_dim(self):
        console.force_color = True
        run = help_text(("run",), 60)
        m = re.search(r"\x1b\[2m(\[config:[^\]]*?\n[^\]]*?\])\x1b\[0m", run)
        self.assertIsNotNone(m)


if __name__ == "__main__":
    unittest.main()
