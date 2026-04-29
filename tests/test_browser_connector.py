import unittest

from browser_connector import BrowserAttachError, choose_best_page, discover_cdp_endpoints


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("bad status")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = responses

    def get(self, url, timeout):
        response = self.responses.get(url)
        if isinstance(response, Exception):
            raise response
        if response is None:
            raise RuntimeError("missing")
        return response


class FakePage:
    def __init__(self, url, title, is_visible, has_focus, fillable_count):
        self.url = url
        self._payload = {
            "title": title,
            "isVisible": is_visible,
            "hasFocus": has_focus,
            "fillableCount": fillable_count,
        }

    def evaluate(self, _script):
        return self._payload


class BrowserConnectorTests(unittest.TestCase):
    def test_discover_cdp_endpoints_filters_valid_debug_targets(self):
        session = FakeSession(
            {
                "http://127.0.0.1:9222/json/version": FakeResponse(
                    {
                        "Browser": "Chrome/123.0",
                        "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/browser/abc",
                    }
                ),
                "http://127.0.0.1:9223/json/version": FakeResponse(
                    {
                        "Browser": "Chrome/124.0",
                    }
                ),
            }
        )

        endpoints = discover_cdp_endpoints(ports=[9222, 9223], session=session)

        self.assertEqual(1, len(endpoints))
        self.assertEqual("http://127.0.0.1:9222", endpoints[0].base_url)
        self.assertEqual("Chrome", endpoints[0].browser_name)
        self.assertEqual("123.0", endpoints[0].browser_version)

    def test_choose_best_page_prefers_fillable_focused_page(self):
        blank_page = FakePage("about:blank", "", False, False, 0)
        form_page = FakePage("https://jobs.example/apply", "Application", True, True, 8)

        best_page = choose_best_page([blank_page, form_page])

        self.assertEqual(form_page, best_page.page)
        self.assertEqual("https://jobs.example/apply", best_page.url)
        self.assertGreater(best_page.score, 10)

    def test_choose_best_page_raises_for_non_fillable_tabs(self):
        with self.assertRaises(BrowserAttachError):
            choose_best_page([FakePage("about:blank", "", False, False, 0)])


if __name__ == "__main__":
    unittest.main()
