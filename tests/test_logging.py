import os
import unittest
from unittest.mock import MagicMock, patch

from logger import setup_logger
from ollama_client import OllamaClient


class TestLogging(unittest.TestCase):
    def setUp(self):
        # Clean up log files before each test
        if not os.path.exists("logs"):
            os.makedirs("logs")
        for file in os.scandir("logs"):
            os.remove(file.path)

    def test_logging_in_ollama_client(self):
        context = setup_logger()

        mock_post = MagicMock()
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {"response": "Test answer"}

        with patch("requests.post", mock_post):
            client = OllamaClient(model="test_model")
            client.generate_answer("Test question", {})

        log_files = [f for f in os.scandir("logs") if f.is_file()]
        self.assertEqual(len(log_files), 1)
        log_file = log_files[0]
        self.assertEqual(log_file.path, str(context.log_file))

        with open(log_file.path, "r") as f:
            log_content = f.read()

        self.assertIn(f"[run_id={context.run_id}]", log_content)
        self.assertIn("Sending prompt to Ollama model and awaiting response.", log_content)
        self.assertIn("Test question", log_content)
        self.assertIn("Received answer from Ollama model.", log_content)
        self.assertNotIn("Test answer", log_content)


if __name__ == "__main__":
    unittest.main()
