import unittest
from pathlib import Path

import main


class MainTests(unittest.TestCase):
    def test_build_parser_uses_default_ollama_model(self):
        parser = main.build_parser()

        args = parser.parse_args(["https://example.com"])

        self.assertEqual("llama3", args.model)

    def test_resolve_target_returns_file_uri_for_local_paths(self):
        target = Path("test_form.html").resolve()

        resolved = main.resolve_target(str(target))

        self.assertEqual(target.as_uri(), resolved)


if __name__ == "__main__":
    unittest.main()
