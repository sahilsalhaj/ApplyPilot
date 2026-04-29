import json
import socket
import tempfile
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

from browser_connector import attach_to_browser, select_target_page
from form_filler import FormFiller


class DummyOllamaClient:
    def generate_answer(self, question, _context):
        if question == "Cover Letter:":
            return "Attached browser cover letter."
        return "Yes"

    def choose_option(self, question, options, _context):
        if question == "Experience Level:":
            return "Senior Level"
        return options[0]["label"] if options else None


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class AttachIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.profile = json.loads(Path("profile.json").read_text(encoding="utf-8"))
        self.full_name = self.profile["personal_info"].get("name") or self.profile["personal_info"].get("full_name")

    def test_attach_mode_reuses_open_tab_and_fills_form(self):
        port = get_free_port()

        with tempfile.TemporaryDirectory() as temp_dir:
            memory_path = Path(temp_dir) / "memory.json"
            target_uri = Path("test_form.html").resolve().as_uri()

            with sync_playwright() as playwright:
                launched_browser = playwright.chromium.launch(
                    headless=True,
                    args=[f"--remote-debugging-port={port}"],
                )
                launched_browser.new_page().goto("about:blank")
                target_page = launched_browser.new_page()
                target_page.goto(target_uri, wait_until="domcontentloaded")

                attached_browser, endpoint = attach_to_browser(
                    playwright,
                    cdp_url=f"http://127.0.0.1:{port}",
                )
                page_candidate = select_target_page(attached_browser)

                filler = FormFiller(
                    page=page_candidate.page,
                    ollama_client=DummyOllamaClient(),
                    profile=self.profile,
                    memory={},
                    memory_path=str(memory_path),
                )
                filler.fill_form()

                values = page_candidate.page.evaluate(
                    """
                    () => ({
                        url: window.location.href,
                        name: document.querySelector('#name').value,
                        email: document.querySelector('#email').value,
                        coverLetter: document.querySelector('#cover_letter').value,
                        experience: document.querySelector('#experience').value,
                    })
                    """
                )

                self.assertEqual(f"http://127.0.0.1:{port}", endpoint.base_url)
                self.assertEqual(target_uri, values["url"])
                self.assertEqual(self.full_name, values["name"])
                self.assertEqual(self.profile["personal_info"]["email"], values["email"])
                self.assertEqual("Attached browser cover letter.", values["coverLetter"])
                self.assertEqual("senior", values["experience"])

                attached_browser.close()
                launched_browser.close()


if __name__ == "__main__":
    unittest.main()
