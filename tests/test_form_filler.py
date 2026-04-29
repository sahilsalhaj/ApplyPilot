import json
import tempfile
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

from form_filler import FormFiller
from ollama_client import OllamaClient


class DummyOllamaClient:
    def __init__(self, answers=None, option_answers=None):
        self.answers = answers or {}
        self.option_answers = option_answers or {}

    def generate_answer(self, question, _context):
        return self.answers.get(question, "Yes")

    def choose_option(self, question, options, _context):
        answer = self.option_answers.get(question, self.answers.get(question))
        if answer is not None:
            return answer
        return options[0]["label"] if options else None


class FailingOllamaClient:
    def generate_answer(self, question, _context):
        raise AssertionError(f"Ollama should not have been called for question: {question}")

    def choose_option(self, question, options, _context):
        raise AssertionError(f"Ollama should not have been called for options: {question}")


class FormFillerTests(unittest.TestCase):
    def setUp(self):
        self.profile = json.loads(Path("profile.json").read_text(encoding="utf-8"))
        self.full_name = self.profile["personal_info"].get("name") or self.profile["personal_info"].get("full_name")

    def test_fill_form_populates_textarea_and_select_fields(self):
        answers = {
            "Cover Letter:": "Custom cover letter.",
            "Experience Level:": "Mid Level",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            memory_path = Path(temp_dir) / "memory.json"
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(Path("test_form.html").resolve().as_uri(), wait_until="domcontentloaded")

                filler = FormFiller(
                    page=page,
                    ollama_client=DummyOllamaClient(answers),
                    profile=self.profile,
                    memory={},
                    memory_path=str(memory_path),
                )
                filler.fill_form()

                values = page.evaluate(
                    """
                    () => ({
                        name: document.querySelector('#name').value,
                        email: document.querySelector('#email').value,
                        coverLetter: document.querySelector('#cover_letter').value,
                        experience: document.querySelector('#experience').value,
                    })
                    """
                )
                browser.close()

            self.assertEqual(self.full_name, values["name"])
            self.assertEqual(self.profile["personal_info"]["email"], values["email"])
            self.assertEqual("Custom cover letter.", values["coverLetter"])
            self.assertEqual("mid", values["experience"])

            saved_memory = json.loads(memory_path.read_text(encoding="utf-8"))
            self.assertEqual("Custom cover letter.", saved_memory["Cover Letter:"])
            self.assertEqual("Mid Level", saved_memory["Experience Level:"])

    def test_profile_mapping_handles_split_name_and_structured_address(self):
        html = """
        <!DOCTYPE html>
        <html>
        <body>
            <form>
                <label for="first_name">First name</label>
                <input type="text" id="first_name" name="first_name">

                <label for="last_name">Last name</label>
                <input type="text" id="last_name" name="last_name">

                <label for="address1">Address line 1</label>
                <input type="text" id="address1" name="address1">

                <label for="address2">Address line 2</label>
                <input type="text" id="address2" name="address2">

                <label for="city">City</label>
                <input type="text" id="city" name="city">

                <label for="postal">Postal/Zip code</label>
                <input type="text" id="postal" name="postal">
            </form>
        </body>
        </html>
        """

        profile = json.loads(json.dumps(self.profile))
        profile["personal_info"]["address"] = {
            "line1": "123 Test Street",
            "line2": "Apartment 4B",
            "city": "Bangalore",
            "state": "Karnataka",
            "country": "India",
            "postal_code": "560001",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            html_path = Path(temp_dir) / "name_address.html"
            html_path.write_text(html, encoding="utf-8")
            memory_path = Path(temp_dir) / "memory.json"

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded")

                filler = FormFiller(
                    page=page,
                    ollama_client=DummyOllamaClient(),
                    profile=profile,
                    memory={},
                    memory_path=str(memory_path),
                )
                filler.fill_form()

                values = page.evaluate(
                    """
                    () => ({
                        firstName: document.querySelector('#first_name').value,
                        lastName: document.querySelector('#last_name').value,
                        address1: document.querySelector('#address1').value,
                        address2: document.querySelector('#address2').value,
                        city: document.querySelector('#city').value,
                        postal: document.querySelector('#postal').value,
                    })
                    """
                )
                browser.close()

            self.assertEqual("Sahil", values["firstName"])
            self.assertEqual("Salhaj", values["lastName"])
            self.assertEqual("123 Test Street", values["address1"])
            self.assertEqual("Apartment 4B", values["address2"])
            self.assertEqual("Bangalore", values["city"])
            self.assertEqual("560001", values["postal"])

    def test_fill_form_leaves_unknown_address_fields_blank_without_bad_fallback(self):
        html = """
        <!DOCTYPE html>
        <html>
        <body>
            <form>
                <label for="address1">Address line 1</label>
                <input type="text" id="address1" name="address1">

                <label for="address2">Address line 2</label>
                <input type="text" id="address2" name="address2">

                <label for="postal">Postal/Zip code</label>
                <input type="text" id="postal" name="postal">
            </form>
        </body>
        </html>
        """

        profile = json.loads(json.dumps(self.profile))
        profile["personal_info"].pop("current_address", None)

        with tempfile.TemporaryDirectory() as temp_dir:
            html_path = Path(temp_dir) / "blank_address_fields.html"
            html_path.write_text(html, encoding="utf-8")
            memory_path = Path(temp_dir) / "memory.json"

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded")

                filler = FormFiller(
                    page=page,
                    ollama_client=DummyOllamaClient(
                        answers={
                            "Address line 1": "Hallucinated Street",
                            "Address line 2": "Imaginary Suite",
                            "Postal/Zip code": "Fake Zip",
                        }
                    ),
                    profile=profile,
                    memory={},
                    memory_path=str(memory_path),
                )
                filler.fill_form()

                values = page.evaluate(
                    """
                    () => ({
                        address1: document.querySelector('#address1').value,
                        address2: document.querySelector('#address2').value,
                        postal: document.querySelector('#postal').value,
                    })
                    """
                )
                browser.close()

            self.assertEqual("", values["address1"])
            self.assertEqual("", values["address2"])
            self.assertEqual("", values["postal"])

    def test_fill_form_handles_radio_and_checkbox_inputs(self):
        html = """
        <!DOCTYPE html>
        <html>
        <body>
            <form>
                <fieldset>
                    <legend>Are you willing to relocate?</legend>
                    <label><input type="radio" name="relocate" value="Yes">Yes</label>
                    <label><input type="radio" name="relocate" value="No">No</label>
                </fieldset>
                <label>
                    <input type="checkbox" id="terms" aria-label="Agree to terms and conditions">
                    I agree
                </label>
            </form>
        </body>
        </html>
        """

        with tempfile.TemporaryDirectory() as temp_dir:
            html_path = Path(temp_dir) / "radio_checkbox.html"
            html_path.write_text(html, encoding="utf-8")
            memory_path = Path(temp_dir) / "memory.json"

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded")

                filler = FormFiller(
                    page=page,
                    ollama_client=DummyOllamaClient(
                        option_answers={"Are you willing to relocate?": "Yes"}
                    ),
                    profile=self.profile,
                    memory={},
                    memory_path=str(memory_path),
                )
                filler.fill_form()

                values = page.evaluate(
                    """
                    () => ({
                        relocate: document.querySelector('input[name="relocate"]:checked')?.value || '',
                        agreed: document.querySelector('#terms').checked,
                    })
                    """
                )
                browser.close()

            self.assertEqual("Yes", values["relocate"])
            self.assertTrue(values["agreed"])

    def test_extract_fields_prefers_group_prompt_over_first_radio_option(self):
        html = """
        <!DOCTYPE html>
        <html>
        <body>
            <form>
                <div class="question-block">
                    <div class="prompt">What is your gender? *</div>
                    <div class="choices">
                        <label><input type="radio" name="gender" value="Female">Female</label>
                        <label><input type="radio" name="gender" value="Male">Male</label>
                        <label><input type="radio" name="gender" value="Prefer not to say">Prefer not to say</label>
                    </div>
                </div>
            </form>
        </body>
        </html>
        """

        profile = json.loads(json.dumps(self.profile))
        profile["common_answers"]["gender"] = "Prefer not to say"

        with tempfile.TemporaryDirectory() as temp_dir:
            html_path = Path(temp_dir) / "group_prompt.html"
            html_path.write_text(html, encoding="utf-8")
            memory_path = Path(temp_dir) / "memory.json"

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded")

                filler = FormFiller(
                    page=page,
                    ollama_client=DummyOllamaClient(
                        option_answers={"What is your gender? *": "Prefer not to say"}
                    ),
                    profile=profile,
                    memory={},
                    memory_path=str(memory_path),
                )
                fields = filler.extract_fields()
                filler.fill_form()

                selected_value = page.evaluate(
                    """
                    () => document.querySelector('input[name="gender"]:checked')?.value || ''
                    """
                )
                browser.close()

            self.assertEqual(1, len(fields))
            self.assertEqual("What is your gender? *", fields[0]["question"])
            self.assertEqual("Prefer not to say", selected_value)

    def test_fill_form_distinguishes_multiple_yes_no_radio_groups(self):
        html = """
        <!DOCTYPE html>
        <html>
        <body>
            <form>
                <div class="question-block">
                    <div>Are you legally authorized to work in the United States?</div>
                    <label><input type="radio" name="authorized" value="Yes">Yes</label>
                    <label><input type="radio" name="authorized" value="No">No</label>
                </div>
                <div class="question-block">
                    <div>Will you now or in the future require sponsorship?</div>
                    <label><input type="radio" name="sponsorship" value="Yes">Yes</label>
                    <label><input type="radio" name="sponsorship" value="No">No</label>
                </div>
            </form>
        </body>
        </html>
        """

        profile = json.loads(json.dumps(self.profile))
        profile["common_answers"]["work_authorized"] = "Yes"

        with tempfile.TemporaryDirectory() as temp_dir:
            html_path = Path(temp_dir) / "multiple_groups.html"
            html_path.write_text(html, encoding="utf-8")
            memory_path = Path(temp_dir) / "memory.json"

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded")

                filler = FormFiller(
                    page=page,
                    ollama_client=DummyOllamaClient(
                        option_answers={
                            "Are you legally authorized to work in the United States?": "Yes",
                            "Will you now or in the future require sponsorship?": "No",
                        }
                    ),
                    profile=profile,
                    memory={},
                    memory_path=str(memory_path),
                )
                fields = filler.extract_fields()
                filler.fill_form()

                values = page.evaluate(
                    """
                    () => ({
                        authorized: document.querySelector('input[name="authorized"]:checked')?.value || '',
                        sponsorship: document.querySelector('input[name="sponsorship"]:checked')?.value || '',
                    })
                    """
                )
                browser.close()

            self.assertEqual(
                [
                    "Are you legally authorized to work in the United States?",
                    "Will you now or in the future require sponsorship?",
                ],
                [field["question"] for field in fields],
            )
            self.assertEqual("Yes", values["authorized"])
            self.assertEqual("No", values["sponsorship"])

    def test_fill_form_skips_leave_blank_honeypot_fields(self):
        html = """
        <!DOCTYPE html>
        <html>
        <body>
            <form>
                <label for="name">Full Name</label>
                <input type="text" id="name" name="name">

                <label for="bot">Leave this field blank</label>
                <input type="text" id="bot" name="website">
            </form>
        </body>
        </html>
        """

        with tempfile.TemporaryDirectory() as temp_dir:
            html_path = Path(temp_dir) / "honeypot.html"
            html_path.write_text(html, encoding="utf-8")
            memory_path = Path(temp_dir) / "memory.json"

            filler_memory = {"Leave this field blank": "Bad cached answer"}

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded")

                filler = FormFiller(
                    page=page,
                    ollama_client=DummyOllamaClient(),
                    profile=self.profile,
                    memory=filler_memory,
                    memory_path=str(memory_path),
                )
                filler.fill_form()

                values = page.evaluate(
                    """
                    () => ({
                        name: document.querySelector('#name').value,
                        bot: document.querySelector('#bot').value,
                    })
                    """
                )
                browser.close()

            self.assertEqual(self.full_name, values["name"])
            self.assertEqual("", values["bot"])

            saved_memory = json.loads(memory_path.read_text(encoding="utf-8"))
            self.assertNotIn("Leave this field blank", saved_memory)

    def test_option_fields_ignore_incompatible_saved_answer_and_use_live_choice(self):
        bad_cached_answer = (
            "As an AI and Machine Learning Engineer with experience in computer vision, "
            "generative AI, NLP, and production ML systems..."
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            memory_path = Path(temp_dir) / "memory.json"
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(Path("test_form.html").resolve().as_uri(), wait_until="domcontentloaded")

                filler = FormFiller(
                    page=page,
                    ollama_client=DummyOllamaClient(
                        option_answers={"Experience Level:": "Senior Level"}
                    ),
                    profile=self.profile,
                    memory={"Experience Level:": bad_cached_answer},
                    memory_path=str(memory_path),
                )
                filler.fill_form()

                selected_value = page.locator("#experience").input_value()
                browser.close()

            self.assertEqual("senior", selected_value)
            saved_memory = json.loads(memory_path.read_text(encoding="utf-8"))
            self.assertEqual("Senior Level", saved_memory["Experience Level:"])

    def test_profile_only_option_fields_do_not_guess_when_profile_value_is_missing(self):
        html = """
        <!DOCTYPE html>
        <html>
        <body>
            <form>
                <label for="country">Country/Region</label>
                <select id="country" name="country">
                    <option value="">Select one</option>
                    <option value="us">United States</option>
                    <option value="in">India</option>
                </select>

                <fieldset>
                    <legend>What is your gender?</legend>
                    <label><input type="radio" name="gender" value="Female">Female</label>
                    <label><input type="radio" name="gender" value="Male">Male</label>
                    <label><input type="radio" name="gender" value="Prefer not to say">Prefer not to say</label>
                </fieldset>
            </form>
        </body>
        </html>
        """

        profile = json.loads(json.dumps(self.profile))
        profile["personal_info"].pop("country", None)
        profile["personal_info"].pop("address", None)
        profile["personal_info"].pop("current_address", None)
        profile["personal_info"].pop("gender", None)
        profile["common_answers"].pop("gender", None)
        profile["personal_info"]["location"] = ""

        with tempfile.TemporaryDirectory() as temp_dir:
            html_path = Path(temp_dir) / "profile_only_option_fields.html"
            html_path.write_text(html, encoding="utf-8")
            memory_path = Path(temp_dir) / "memory.json"

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded")

                filler = FormFiller(
                    page=page,
                    ollama_client=DummyOllamaClient(
                        option_answers={
                            "Country/Region": "United States",
                            "What is your gender?": "Female",
                        }
                    ),
                    profile=profile,
                    memory={},
                    memory_path=str(memory_path),
                )
                filler.fill_form()

                values = page.evaluate(
                    """
                    () => ({
                        country: document.querySelector('#country').value,
                        gender: document.querySelector('input[name="gender"]:checked')?.value || '',
                    })
                    """
                )
                browser.close()

            self.assertEqual("", values["country"])
            self.assertEqual("", values["gender"])

    def test_fill_form_supports_temporal_picker_inputs_from_saved_answers(self):
        html = """
        <!DOCTYPE html>
        <html>
        <body>
            <form>
                <label for="available_date">Available start date</label>
                <input type="date" id="available_date" name="available_date">

                <label for="preferred_month">Preferred joining month</label>
                <input type="month" id="preferred_month" name="preferred_month">

                <label for="interview_time">Best interview time</label>
                <input type="time" id="interview_time" name="interview_time">

                <label for="graduation_week">Expected graduation week</label>
                <input type="week" id="graduation_week" name="graduation_week">

                <label for="portfolio_slot">Portfolio review slot</label>
                <input type="datetime-local" id="portfolio_slot" name="portfolio_slot">
            </form>
        </body>
        </html>
        """

        saved_answers = {
            "Available start date": "2026-07-01",
            "Preferred joining month": "2026-07",
            "Best interview time": "10:30",
            "Expected graduation week": "2026-W27",
            "Portfolio review slot": "2026-07-01T10:30",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            html_path = Path(temp_dir) / "temporal_inputs.html"
            html_path.write_text(html, encoding="utf-8")
            memory_path = Path(temp_dir) / "memory.json"

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded")

                filler = FormFiller(
                    page=page,
                    ollama_client=DummyOllamaClient(),
                    profile=self.profile,
                    memory=dict(saved_answers),
                    memory_path=str(memory_path),
                )
                filler.fill_form()

                values = page.evaluate(
                    """
                    () => ({
                        date: document.querySelector('#available_date').value,
                        month: document.querySelector('#preferred_month').value,
                        time: document.querySelector('#interview_time').value,
                        week: document.querySelector('#graduation_week').value,
                        datetime: document.querySelector('#portfolio_slot').value,
                    })
                    """
                )
                browser.close()

            self.assertEqual("2026-07-01", values["date"])
            self.assertEqual("2026-07", values["month"])
            self.assertEqual("10:30", values["time"])
            self.assertEqual("2026-W27", values["week"])
            self.assertEqual("2026-07-01T10:30", values["datetime"])

    def test_fill_form_splits_address_across_line1_and_line2_when_needed(self):
        profile = json.loads(json.dumps(self.profile))
        profile["personal_info"]["current_address"] = {
            "full": "Durga Petals Apartment, next to Rainbow Children's Hospital, Ferns City, Doddanekundi, Bangalore, Karnataka 560037",
            "city": "Bangalore",
            "state": "Karnataka",
            "country": "India",
            "pincode": "560037",
        }

        filler = FormFiller(
            page=None,
            ollama_client=DummyOllamaClient(),
            profile=profile,
            memory={},
            memory_path="memory.json",
        )
        filler.active_fields = [
            {
                "question": "Address line 1 (Street address, P.O. Box, etc...)",
                "name": "address1",
                "field_id": "address1",
                "placeholder": "",
                "autocomplete": "",
                "input_type": "text",
                "tag_name": "input",
                "max_length": 45,
            },
            {
                "question": "Address line 2 (Unit, suite, etc...)",
                "name": "address2",
                "field_id": "address2",
                "placeholder": "",
                "autocomplete": "",
                "input_type": "text",
                "tag_name": "input",
                "max_length": None,
            },
        ]

        address1 = filler._answer_from_profile(
            "Address line 1 (Street address, P.O. Box, etc...)",
            filler.active_fields[0],
        )
        address2 = filler._answer_from_profile(
            "Address line 2 (Unit, suite, etc...)",
            filler.active_fields[1],
        )

        self.assertEqual("Durga Petals Apartment", address1)
        self.assertIn("Rainbow Children's Hospital", address2)

    def test_ambiguous_binary_questions_default_to_no_without_ollama(self):
        filler = FormFiller(
            page=None,
            ollama_client=FailingOllamaClient(),
            profile=self.profile,
            memory={},
            memory_path="memory.json",
        )
        options = [{"label": "Yes", "value": "Yes"}, {"label": "No", "value": "No"}]

        for question in [
            "Are you ex-military (transitioning or former member of your country's Armed Forces)?",
            "Are you a member of the Reserve Forces of your country?",
            "Are you a military spouse?",
        ]:
            field = {
                "question": question,
                "name": "",
                "field_id": "",
                "placeholder": "",
                "autocomplete": "",
                "input_type": "radio",
                "tag_name": "input",
            }
            self.assertEqual("No", filler._default_ambiguous_binary_option(field, options))

    def test_follow_up_questions_receive_recent_answer_context(self):
        filler = FormFiller(
            page=None,
            ollama_client=DummyOllamaClient(),
            profile=self.profile,
            memory={},
            memory_path="memory.json",
        )
        filler.run_answer_history = [
            {
                "question": "Describe your experience with RAG systems.",
                "answer": "I built a Renault log analysis platform with RAG, hybrid retrieval, and multi-hop reasoning.",
            }
        ]

        context = filler._build_llm_context("Can you elaborate more on that RAG project?")

        self.assertEqual(1, len(context["recent_form_answers"]))
        self.assertIn("Renault log analysis platform", context["recent_form_answers"][0])

    def test_expected_graduation_date_uses_june_2026(self):
        filler = FormFiller(
            page=None,
            ollama_client=DummyOllamaClient(),
            profile=self.profile,
            memory={},
            memory_path="memory.json",
        )

        answer = filler._answer_from_profile(
            "Expected graduation date",
            {
                "question": "Expected graduation date",
                "name": "",
                "field_id": "",
                "placeholder": "",
                "autocomplete": "",
                "input_type": "text",
                "tag_name": "input",
            },
        )

        self.assertEqual("2026-06", answer)

    def test_build_llm_context_collects_multiple_relevant_highlights(self):
        filler = FormFiller(
            page=None,
            ollama_client=DummyOllamaClient(),
            profile=self.profile,
            memory={},
            memory_path="memory.json",
        )

        context = filler._build_llm_context(
            "Describe your experience building RAG systems and production AI platforms."
        )

        self.assertTrue(context["relevant_experience"])
        self.assertTrue(context["relevant_projects"])
        self.assertGreaterEqual(len(context["relevant_highlights"]), 2)
        self.assertTrue(
            any("Log Analysis" in highlight or "RAG" in highlight for highlight in context["relevant_highlights"])
        )
        self.assertIn("Ollama", context["relevant_skills"])

    def test_current_profile_schema_maps_nested_address_fields(self):
        filler = FormFiller(
            page=None,
            ollama_client=DummyOllamaClient(),
            profile=self.profile,
            memory={},
            memory_path="memory.json",
        )

        field = {
            "question": "Address line 1 (Street address, P.O. Box, etc...) This field is required",
            "name": "",
            "field_id": "",
            "placeholder": "",
            "autocomplete": "",
            "input_type": "text",
            "tag_name": "input",
        }

        address_line1 = filler._answer_from_profile(field["question"], field)
        postal_code = filler._answer_from_profile(
            "Postal/Zip code This field is required",
            {**field, "question": "Postal/Zip code This field is required"},
        )
        country = filler._answer_from_profile("Country/Region", {**field, "question": "Country/Region"})
        candidate_summary = filler._build_llm_context(
            "Describe your experience with RAG systems and production AI workflows."
        )["candidate_summary"]

        self.assertIn("Durga Petals Apartment", address_line1)
        self.assertEqual("560037", postal_code)
        self.assertEqual("India", country)
        self.assertIn("AI and Machine Learning Engineer", candidate_summary)

    def test_current_profile_schema_builds_relevant_experience_context(self):
        filler = FormFiller(
            page=None,
            ollama_client=DummyOllamaClient(),
            profile=self.profile,
            memory={},
            memory_path="memory.json",
        )

        context = filler._build_llm_context(
            "Describe your experience with RAG systems and production AI workflows."
        )

        self.assertTrue(context["relevant_experience"])
        self.assertTrue(any("Renault Group" in item for item in context["relevant_experience"]))
        self.assertTrue(any("RAG" in item for item in context["relevant_highlights"]))


class OllamaClientTests(unittest.TestCase):
    def test_blank_response_is_normalized_to_empty_string(self):
        client = OllamaClient(model="llama3")
        client._request_answer = lambda _prompt, temperature: "The answer to this question is BLANK, as the candidate summary does not provide a first name."
        client._should_retry = lambda _answer, _context: False

        answer = client.generate_answer("First name", {})

        self.assertEqual("", answer)

    def test_prompt_uses_first_person_natural_tone_and_highlight_guidance(self):
        client = OllamaClient(model="llama3")
        prompt = client._build_prompt(
            "Why are you interested in this role?",
            {
                "question_focus": "Why are you interested in this role?",
                "candidate_summary": "AI engineer building production systems.",
                "relevant_experience": ["Renault Group | AI Intern | Built a log analysis platform with RAG."],
                "relevant_projects": ["CrewOps Autonomous DevOps System | Automated planning and validation."],
                "relevant_skills": ["Python", "Ollama", "LangChain"],
                "relevant_highlights": [
                    "Renault Group - AI Intern: Engineered AI-powered log analysis platform using RAG."
                ],
            },
        )

        self.assertIn("Write in first person", prompt)
        self.assertIn("professional, natural, specific, and human", prompt)
        self.assertIn("combine the best 2-3 into one cohesive answer", prompt)
        self.assertIn("Question Focus:", prompt)
        self.assertIn("Best Matching Highlights:", prompt)

    def test_generated_answer_cleanup_removes_prefixes_and_bullets(self):
        client = OllamaClient(model="llama3")

        cleaned = client._clean_generated_answer(
            'Answer: - I built production AI systems.\n- I deployed RAG workflows with Ollama.'
        )

        self.assertEqual(
            "I built production AI systems. I deployed RAG workflows with Ollama.",
            cleaned,
        )

    def test_truncate_answer_prefers_sentence_boundary(self):
        client = OllamaClient(model="llama3")
        answer = (
            "I built an AI-powered log analysis platform using RAG and multi-hop reasoning. "
            "I also deployed edge AI assistants for real-time inference in vehicle systems. "
            "This sentence should be dropped if the limit is small enough."
        )

        truncated = client._truncate_answer(answer, 150)

        self.assertTrue(truncated.endswith("."))
        self.assertNotIn("This sentence should be dropped", truncated)


if __name__ == "__main__":
    unittest.main()
