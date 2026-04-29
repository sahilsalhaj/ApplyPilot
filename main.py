import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any


from playwright.sync_api import sync_playwright

from browser_connector import attach_to_browser, select_target_page
from form_filler import FormFiller
from logger import setup_logger
from ollama_client import OllamaClient


def load_json_file(path: str, default: dict[str, Any]) -> dict[str, Any]:
    file_path = Path(path)

    if not file_path.exists():
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(json.dumps(default, indent=2), encoding="utf-8")
        return default.copy()

    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON in {file_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise RuntimeError(f"Expected a JSON object in {file_path}.")

    return data


def resolve_target(target: str) -> str:
    candidate = Path(target).expanduser()
    if candidate.exists():
        return candidate.resolve().as_uri()
    return target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autofill a job application form with Playwright and Ollama."
    )
    parser.add_argument(
        "url",
        nargs="?",
        help="Optional job application URL or local HTML path for direct-open mode",
    )
    parser.add_argument(
        "--mode",
        choices=["attach", "open"],
        help="Attach to an already-open Chromium tab or open the target URL directly",
    )
    parser.add_argument(
        "--model",
        default=OllamaClient.DEFAULT_MODEL,
        help="Ollama model name",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Base URL for the Ollama server",
    )
    parser.add_argument(
        "--profile",
        default="profile.json",
        help="Path to the profile JSON file",
    )
    parser.add_argument(
        "--memory",
        default="memory.json",
        help="Path to the memory JSON file",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run the launched browser in headless mode for direct-open mode",
    )
    parser.add_argument(
        "--cdp-url",
        help="Browser CDP URL, for example http://127.0.0.1:9222",
    )
    parser.add_argument(
        "--cdp-host",
        default="127.0.0.1",
        help="Host to scan for an already-open Chromium browser with remote debugging enabled",
    )
    parser.add_argument(
        "--cdp-port",
        dest="cdp_ports",
        action="append",
        type=int,
        help="Remote debugging port to scan. Repeat to scan multiple ports.",
    )
    parser.add_argument(
        "--page-url-contains",
        help="Prefer an attached tab whose URL contains this text",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging verbosity for the run log file",
    )
    parser.add_argument(
        "--log-dir",
        default="logs",
        help="Directory where per-run log files are written",
    )
    return parser


def resolve_mode(args: argparse.Namespace) -> str:
    if args.mode:
        return args.mode
    if args.url:
        return "open"
    return "attach"


def format_page_label(page) -> str:
    title = (page.title or "").strip() if hasattr(page, "title") else ""
    url = (page.url or "").strip() if hasattr(page, "url") else ""
    if title and url:
        return f"{title} ({url})"
    return title or url or "untitled page"


def main() -> None:
    args = build_parser().parse_args()
    log_context = setup_logger(log_dir=args.log_dir, level=args.log_level)
    logger = logging.getLogger(__name__)
    mode = resolve_mode(args)

    if mode == "open" and not args.url:
        raise RuntimeError("Direct-open mode requires a URL or local HTML path.")

    logger.info(
        "Starting autofill run. mode=%s profile=%s memory=%s model=%s ollama_url=%s",
        mode,
        args.profile,
        args.memory,
        args.model,
        args.ollama_url,
    )

    profile = load_json_file(args.profile, {})
    memory = load_json_file(args.memory, {})
    ollama_client = OllamaClient(model=args.model, base_url=args.ollama_url)
    resolved_model = ollama_client.ensure_model_available()

    print(f"Run ID: {log_context.run_id}")
    print(f"Log file: {log_context.log_file}")
    print(f"Using Ollama model: {resolved_model}")

    with sync_playwright() as playwright:
        browser = None
        page = None
        close_browser = False

        if mode == "attach":
            browser, endpoint = attach_to_browser(
                playwright,
                cdp_url=args.cdp_url,
                host=args.cdp_host,
                ports=args.cdp_ports,
            )
            target_page = select_target_page(browser, page_url_contains=args.page_url_contains)
            page = target_page.page
            logger.info(
                "Attached to browser endpoint %s (%s %s).",
                endpoint.base_url,
                endpoint.browser_name,
                endpoint.browser_version,
            )
            print(
                "Attached to browser: "
                f"{endpoint.browser_name} {endpoint.browser_version} via {endpoint.base_url}"
            )
            print(f"Using open tab: {format_page_label(target_page)}")
        else:
            browser = playwright.chromium.launch(headless=args.headless)
            page = browser.new_page()
            close_browser = True
            logger.info("Launched new Chromium browser. headless=%s", args.headless)

        filler = FormFiller(
            page=page,
            ollama_client=ollama_client,
            profile=profile,
            memory=memory,
            memory_path=args.memory,
        )

        try:
            if mode == "open":
                logger.info("Opening target URL: %s", args.url)
                filler.open_page(resolve_target(args.url))
            filler.fill_form()
            logger.info("Form autofill completed successfully.")
            print("\nForm autofill complSahileted.")
        finally:
            if close_browser and browser is not None:
                browser.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc