from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import requests
from playwright.sync_api import Browser, BrowserContext, Error as PlaywrightError, Page, Playwright
from requests import RequestException


FILLABLE_SELECTOR = (
    'input:not([type="hidden"]):not([type="submit"]):not([type="button"]):'
    'not([type="file"]):not([type="password"]):not([type="search"]):not([disabled]), '
    "textarea:not([disabled]), select:not([disabled])"
)
DEFAULT_CDP_PORTS = tuple(range(9222, 9233))
KNOWN_EMPTY_URLS = {
    "",
    "about:blank",
    "chrome://newtab/",
    "edge://newtab/",
}


class BrowserAttachError(RuntimeError):
    """Raised when the script cannot attach to an already-open browser."""


@dataclass(frozen=True)
class CdpEndpoint:
    base_url: str
    browser_name: str
    browser_version: str


@dataclass(frozen=True)
class PageCandidate:
    page: Page
    url: str
    title: str
    is_visible: bool
    has_focus: bool
    fillable_count: int
    score: int


def discover_cdp_endpoints(
    host: str = "127.0.0.1",
    ports: Sequence[int] | None = None,
    timeout: float = 1.0,
    session: Any = requests,
) -> list[CdpEndpoint]:
    endpoints: list[CdpEndpoint] = []

    for port in ports or DEFAULT_CDP_PORTS:
        base_url = f"http://{host}:{port}"
        try:
            response = session.get(f"{base_url}/json/version", timeout=timeout)
            response.raise_for_status()
        except RequestException:
            continue

        try:
            payload = response.json()
        except ValueError:
            continue

        if not payload.get("webSocketDebuggerUrl"):
            continue

        browser_name, _, browser_version = str(payload.get("Browser", "")).partition("/")
        endpoints.append(
            CdpEndpoint(
                base_url=base_url,
                browser_name=browser_name or "Chromium",
                browser_version=browser_version or "unknown",
            )
        )

    return endpoints


def attach_to_browser(
    playwright: Playwright,
    cdp_url: str | None = None,
    host: str = "127.0.0.1",
    ports: Sequence[int] | None = None,
) -> tuple[Browser, CdpEndpoint]:
    if cdp_url:
        try:
            browser = playwright.chromium.connect_over_cdp(cdp_url)
        except PlaywrightError as exc:
            raise BrowserAttachError(
                f"Could not connect to the browser at {cdp_url}. "
                "Make sure it was started with remote debugging enabled."
            ) from exc

        return browser, CdpEndpoint(cdp_url, "Chromium", "unknown")

    endpoints = discover_cdp_endpoints(host=host, ports=ports)
    if not endpoints:
        scanned_ports = ", ".join(str(port) for port in (ports or DEFAULT_CDP_PORTS))
        raise BrowserAttachError(
            "Could not find an already-open Chromium browser with remote debugging enabled. "
            "Start Chrome/Edge/Chromium with `--remote-debugging-port=9222`, keep your target tab open, "
            f"and rerun the script. Scanned ports: {scanned_ports}."
        )

    last_error: Exception | None = None
    for endpoint in endpoints:
        try:
            browser = playwright.chromium.connect_over_cdp(endpoint.base_url)
            return browser, endpoint
        except PlaywrightError as exc:
            last_error = exc

    raise BrowserAttachError(
        "Found debuggable browser endpoints, but none accepted a Playwright CDP connection."
    ) from last_error


def get_browser_pages(browser: Browser) -> list[Page]:
    pages: list[Page] = []
    for context in browser.contexts:
        pages.extend(_get_context_pages(context))
    return pages


def select_target_page(browser: Browser, page_url_contains: str | None = None) -> PageCandidate:
    pages = get_browser_pages(browser)
    if not pages:
        raise BrowserAttachError("The attached browser does not have any open pages.")

    return choose_best_page(pages, page_url_contains=page_url_contains)


def choose_best_page(pages: Iterable[Page], page_url_contains: str | None = None) -> PageCandidate:
    candidates = [inspect_page(page, page_url_contains=page_url_contains) for page in pages]
    if not candidates:
        raise BrowserAttachError("No pages were available to inspect.")

    candidates.sort(key=lambda candidate: candidate.score, reverse=True)
    best_candidate = candidates[0]
    if best_candidate.score < 10:
        raise BrowserAttachError(
            "I attached to the browser, but none of the open tabs looked like a fillable application page. "
            "Open the form tab you want to fill and try again, or use `--page-url-contains` to target it."
        )

    return best_candidate


def inspect_page(page: Page, page_url_contains: str | None = None) -> PageCandidate:
    url = (page.url or "").strip()
    title = ""
    is_visible = False
    has_focus = False
    fillable_count = 0

    try:
        state = page.evaluate(
            f"""
            () => {{
                const fillableCount = document.querySelectorAll('{FILLABLE_SELECTOR}').length;
                return {{
                    title: document.title || "",
                    isVisible: document.visibilityState === "visible",
                    hasFocus: document.hasFocus(),
                    fillableCount,
                }};
            }}
            """
        )
        title = str(state.get("title", "")).strip()
        is_visible = bool(state.get("isVisible"))
        has_focus = bool(state.get("hasFocus"))
        fillable_count = int(state.get("fillableCount", 0))
    except PlaywrightError:
        pass

    score = 0
    normalized_url = url.lower()
    if page_url_contains and page_url_contains.lower() in normalized_url:
        score += 80
    if has_focus:
        score += 50
    if is_visible:
        score += 25
    if url not in KNOWN_EMPTY_URLS:
        score += 10
    score += min(fillable_count, 20)

    return PageCandidate(
        page=page,
        url=url,
        title=title,
        is_visible=is_visible,
        has_focus=has_focus,
        fillable_count=fillable_count,
        score=score,
    )


def _get_context_pages(context: BrowserContext) -> list[Page]:
    return list(context.pages)
