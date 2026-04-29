# Agentic Web

`agentic_web` uses Playwright plus a locally hosted Ollama model to autofill job application forms with a mix of deterministic profile data, saved memory, and context-aware LLM answers.

## How The Project Works

The runtime flow is:

1. `main.py` loads `profile.json` and `memory.json`, initializes per-run logging, and connects to Ollama.
2. `browser_connector.py` either attaches to an already open Chromium instance over CDP or lets Playwright open a fresh browser.
3. `form_filler.py` scans visible fillable fields, extracts the best available question text, and decides how to answer each field.
4. Answers come from:
   - direct profile mappings for factual fields like name, email, location, education, work authorization, and similar fields
   - saved `memory.json` entries when they still fit the current field safely
   - Ollama for open-ended answers and live option selection when deterministic data is not enough
5. Each run writes a dedicated log file under `logs/`.

## Setup

1. Install dependencies.

```bash
pip install -r requirements.txt
python3 -m playwright install
```

2. Make sure Ollama is running locally.

```bash
ollama serve
ollama pull llama3
```

3. Prepare `profile.json`.

If `profile.json` or `memory.json` is missing, the app will create an empty JSON object automatically. In practice you should populate `profile.json` with your details before running. The current repository already includes a working sample profile format, and you can also copy [`profile.example.json`](/home/rntbci/All_projects_with_versions/Agentic%20AI/agentic_web/profile.example.json) as a starter template.

## Running

### Attach Mode

Recommended when you want the script to reuse a browser window you already opened manually.

1. Start Chrome or Chromium with remote debugging enabled.

```bash
google-chrome --remote-debugging-port=9222 --user-data-dir=~/.config/google-chrome-dev &
```

2. Open the target application page in that browser.

3. Run:

```bash
python3 main.py
```

Useful flags:

```bash
python3 main.py --page-url-contains greenhouse
python3 main.py --cdp-url http://127.0.0.1:9222
python3 main.py --cdp-port 9222 --cdp-port 9223
```

### Open Mode

Use this when you want Playwright to open the form directly.

```bash
python3 main.py --mode open --headless https://example.com/apply
```

You can also point at a local HTML file:

```bash
python3 main.py complex_form.html
```

## Logging

Logging is now organized cleanly per run:

- Every execution gets a unique run ID.
- Every execution writes to its own file in `logs/` as `run_<run_id>.log`.
- The terminal shows the run ID and log file path at startup.
- The log file captures the high-level autofill flow, field handling, browser attach/open activity, and Ollama request lifecycle.
- Prompt bodies and raw model responses are logged only at `DEBUG` level to keep normal logs readable.

Useful flags:

```bash
python3 main.py --log-level INFO
python3 main.py --log-level DEBUG
python3 main.py --log-dir logs
```

## Prompting And Answer Quality

The Ollama prompt is tuned to:

- answer in first person, as if you wrote it
- stay professional, natural, and human instead of sounding templated
- combine the strongest 2-3 matching points when several relevant experiences apply
- avoid inventing facts, dates, project names, metrics, or responsibilities
- keep short factual answers compact and long-form answers concise

The form filler also sends richer context to Ollama, including:

- candidate summary
- most relevant experience entries
- most relevant projects
- matched skills
- matched highlights from detailed work bullets
- relevant certifications, research, and patent context
- recent in-run answers when a later question clearly looks like a follow-up
- education or preference facts when the question needs them

It also applies a few safety-first heuristics before reaching for the model:

- structured personal fields such as address, graduation, and work authorization are answered deterministically from `profile.json` when possible
- address line 1 and address line 2 can be split intelligently when the page expects separate address fields or line 1 has a length limit
- ambiguous yes/no questions default to `No` unless the profile clearly supports `Yes`, which avoids risky over-claiming on military, legal, or similar disclosures

## Tests

Run the full automated suite with:

```bash
python3 -m unittest discover -s tests -v
```

The current tests cover:

- browser attach and page targeting
- textareas, selects, radios, and checkboxes
- grouped yes/no radio handling
- ambiguous binary default-`No` behavior
- honeypot skipping
- profile-only field safety
- logging file creation
- address line 1 and line 2 splitting
- follow-up memory context selection
- temporal picker inputs such as `date`, `month`, `time`, `week`, and `datetime-local`
- expected graduation date handling
- prompt cleanup and first-person tone guidance

## Project Files

- [`main.py`](/home/rntbci/All_projects_with_versions/Agentic%20AI/agentic_web/main.py): CLI entrypoint and run orchestration
- [`browser_connector.py`](/home/rntbci/All_projects_with_versions/Agentic%20AI/agentic_web/browser_connector.py): CDP discovery and target-page selection
- [`form_filler.py`](/home/rntbci/All_projects_with_versions/Agentic%20AI/agentic_web/form_filler.py): field extraction, answer resolution, interaction logic, and memory persistence
- [`ollama_client.py`](/home/rntbci/All_projects_with_versions/Agentic%20AI/agentic_web/ollama_client.py): local Ollama integration and prompt construction
- [`logger.py`](/home/rntbci/All_projects_with_versions/Agentic%20AI/agentic_web/logger.py): per-run logging setup
