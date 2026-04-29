import json
import logging
import re
from pathlib import Path
from typing import Any


FILLABLE_SELECTOR = (
    'input:not([type="hidden"]):not([type="submit"]):not([type="button"]):'
    'not([type="file"]):not([type="password"]):not([type="search"]):not([disabled]), '
    "textarea:not([disabled]), select:not([disabled])"
)


class FormFiller:
    QUESTION_STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "about",
        "can",
        "describe",
        "do",
        "for",
        "have",
        "how",
        "in",
        "is",
        "of",
        "on",
        "tell",
        "the",
        "this",
        "to",
        "what",
        "with",
        "work",
        "worked",
        "working",
        "would",
        "you",
        "your",
        "experience",
        "system",
        "systems",
    }

    DEFAULT_SKILL_PRIORITY = [
        "Python",
        "Ollama",
        "LangChain",
        "FAISS",
        "PyTorch",
        "TensorFlow",
        "Transformers",
        "YOLO",
        "OpenCV",
    ]
    TEMPORAL_INPUT_TYPES = {"date", "datetime-local", "month", "time", "week"}

    SKIP_INPUT_TYPES = {"password", "search"}
    SKIP_AUTOCOMPLETE_VALUES = {"current-password", "new-password", "one-time-code"}
    LEAVE_BLANK_PATTERNS = (
        "leave this field blank",
        "leave blank",
        "do not fill",
        "if you are human",
        "anti spam",
        "honeypot",
    )
    SKIP_QUESTION_PATTERNS = (
        "search google or type a url",
        "search for jobs",
        "search jobs",
        "captcha",
        "verification code",
        "one time password",
        "otp",
        "password is hidden",
    )
    AFFIRMATIVE_ANSWERS = {
        "1",
        "accept",
        "accepted",
        "agree",
        "allow",
        "authorized",
        "available",
        "check",
        "checked",
        "confirm",
        "confirmed",
        "consent",
        "eligible",
        "enabled",
        "immediate",
        "open",
        "true",
        "willing",
        "yes",
    }
    NEGATIVE_ANSWERS = {
        "0",
        "decline",
        "disagree",
        "false",
        "n",
        "na",
        "n a",
        "no",
        "none",
        "not applicable",
        "not now",
        "off",
        "unchecked",
    }

    def __init__(self, page, ollama_client, profile: dict, memory: dict, memory_path: str):
        self.page = page
        self.ollama_client = ollama_client
        self.profile = profile
        self.memory = memory
        self.memory_path = Path(memory_path)
        self.logger = logging.getLogger(__name__)
        self.active_fields: list[dict[str, Any]] = []
        self.run_answer_history: list[dict[str, str]] = []

    def open_page(self, url: str) -> None:
        print(f"Opening page: {url}")
        self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
        self.page.wait_for_load_state("networkidle", timeout=60000)

    def extract_fields(self) -> list[dict[str, Any]]:
        elements = self.page.query_selector_all(FILLABLE_SELECTOR)
        fields: list[dict[str, Any]] = []
        seen_radio_groups: set[str] = set()

        for element in elements:
            if not element.is_visible():
                continue

            tag_name = element.evaluate("(node) => node.tagName.toLowerCase()")
            input_type = (element.get_attribute("type") or "").lower()
            field_id = (element.get_attribute("id") or "").strip()
            name = (element.get_attribute("name") or "").strip()
            placeholder = (element.get_attribute("placeholder") or "").strip()
            autocomplete = (element.get_attribute("autocomplete") or "").strip().lower()
            raw_max_length = (element.get_attribute("maxlength") or "").strip()
            max_length = int(raw_max_length) if raw_max_length.isdigit() else None

            if input_type == "radio":
                question = self._get_grouped_choice_question(element) or self._get_question(element)
            else:
                question = self._get_question(element)

            if input_type == "radio" and question and self._question_matches_group_option(element, question):
                fallback_question = self._humanize_identifier(name or field_id or placeholder)
                if fallback_question and self._normalize(fallback_question) != self._normalize(question):
                    question = fallback_question

            if not question:
                question = self._humanize_identifier(name or field_id or placeholder)

            if not question:
                print("Skipping field with no readable question/label.")
                continue

            group_name = name
            if input_type == "radio":
                group_key = group_name or question
                if group_key in seen_radio_groups:
                    continue
                seen_radio_groups.add(group_key)

            fields.append(
                {
                    "element": element,
                    "tag_name": tag_name,
                    "input_type": input_type,
                    "question": question,
                    "group_name": group_name,
                    "field_id": field_id,
                    "name": name,
                    "placeholder": placeholder,
                    "autocomplete": autocomplete,
                    "max_length": max_length,
                }
            )

        return fields

    def fill_form(self) -> None:
        fields = self.extract_fields()
        self.active_fields = fields
        self.logger.info("Detected %d fields.", len(fields))
        print(f"Detected {len(fields)} field(s).")

        for field in fields:
            question = field["question"]
            self.logger.info("Processing question: %s", question)
            print(f"\nQuestion: {question}")

            try:
                if self._should_leave_blank(field):
                    self.logger.info("Leaving field blank based on pattern match.")
                    print("Leaving this field blank intentionally.")
                    self._forget_cached_answer(question)
                    continue

                if self._should_skip_field(field):
                    self.logger.info("Skipping field based on skip rules.")
                    print("Skipping field because it should not be auto-filled safely.")
                    self._forget_cached_answer(question)
                    continue

                answer = self._get_answer(field)
                if answer is None:
                    self.logger.info("No answer found, leaving field unchanged.")
                    print("No safe answer found; leaving field unchanged.")
                    continue

                printable_answer = answer if answer else "[blank]"
                self.logger.info("Got answer: %s", printable_answer)
                print(f"Answer: {printable_answer}")
                self._fill_field(field, answer)
                self._record_run_answer(field, answer)
            except Exception as exc:
                self.logger.error("Error filling field '%s': %s", question, exc)
                print(f"Error filling field '{question}': {exc}")

        self._save_memory()

    def _get_question(self, element) -> str:
        question = element.evaluate(
            """
            (node) => {
                const clean = (text) => (text || "").replace(/\s+/g, " ").trim();
                const humanize = (text) => clean((text || "").replace(/[_-]+/g, " "));
                const candidates = [];
                const seen = new Set();

                const addCandidate = (text, maxLength = 180) => {
                    const value = clean(text);
                    if (!value || value.length > maxLength || seen.has(value)) {
                        return;
                    }
                    seen.add(value);
                    candidates.push(value);
                };

                addCandidate(node.getAttribute("aria-label"));

                const labelledBy = clean(node.getAttribute("aria-labelledby"));
                if (labelledBy) {
                    const text = labelledBy
                        .split(" ")
                        .map((id) => document.getElementById(id))
                        .filter(Boolean)
                        .map((el) => clean(el.innerText || el.textContent))
                        .join(" ");
                    addCandidate(text);
                }

                const inputType = clean(node.getAttribute("type")).toLowerCase();
                if (inputType === "radio" || inputType === "checkbox") {
                    const fieldset = node.closest("fieldset");
                    if (fieldset) {
                        addCandidate(fieldset.querySelector("legend")?.innerText || fieldset.querySelector("legend")?.textContent);
                    }
                }

                const fieldset = node.closest("fieldset");
                if (fieldset) {
                    addCandidate(fieldset.querySelector("legend")?.innerText || fieldset.querySelector("legend")?.textContent);
                }

                addCandidate(node.getAttribute("placeholder"), 120);

                let previous = node.previousElementSibling;
                for (let index = 0; previous && index < 3; index += 1) {
                    addCandidate(previous.innerText || previous.textContent, 120);
                    previous = previous.previousElementSibling;
                }

                const nearestContainer = node.closest(".field, .form-group, .form-field, .question, .control");
                if (nearestContainer) {
                    const labels = nearestContainer.querySelectorAll("label, legend, .label, .question, .field-label");
                    for (const label of labels) {
                        if (label.contains(node)) {
                            continue;
                        }
                        addCandidate(label.innerText || label.textContent, 160);
                    }
                }

                if (node.id) {
                    const label = document.querySelector(`label[for="${node.id}"]`);
                    if (label) {
                        addCandidate(label.innerText || label.textContent);
                    }
                }

                const wrapperLabel = node.closest("label");
                if (wrapperLabel) {
                    addCandidate(wrapperLabel.innerText || wrapperLabel.textContent);
                }

                addCandidate(humanize(node.getAttribute("name")), 80);
                addCandidate(humanize(node.id), 80);

                return candidates[0] || "";
            }
            """
        )

        question = re.sub(r"\s+", " ", question or "").strip()
        return question[:200]

    def _get_grouped_choice_question(self, element) -> str:
        question = element.evaluate(
            """
            (node) => {
                const clean = (text) => (text || "").replace(/\s+/g, " ").trim();
                const humanize = (text) => clean((text || "").replace(/[_-]+/g, " "));
                const candidates = [];
                const seen = new Set();
                const inputType = clean(node.getAttribute("type")).toLowerCase();
                const groupName = clean(node.getAttribute("name"));

                const getLabelText = (target) => {
                    if (!target) {
                        return "";
                    }
                    const ariaLabel = clean(target.getAttribute("aria-label"));
                    if (ariaLabel) {
                        return ariaLabel;
                    }
                    if (target.id) {
                        const linkedLabel = document.querySelector(`label[for="${target.id}"]`);
                        if (linkedLabel) {
                            return clean(linkedLabel.innerText || linkedLabel.textContent);
                        }
                    }
                    const wrapperLabel = target.closest("label");
                    if (wrapperLabel) {
                        return clean(wrapperLabel.innerText || wrapperLabel.textContent);
                    }
                    return clean(target.value);
                };

                const optionTexts = new Set();
                const peers = Array.from(document.querySelectorAll(`input[type="${inputType}"]`))
                    .filter((item) => clean(item.getAttribute("name")) === groupName);

                for (const peer of peers.length ? peers : [node]) {
                    const optionLabel = getLabelText(peer);
                    if (optionLabel) {
                        optionTexts.add(optionLabel);
                    }
                    const optionValue = clean(peer.value);
                    if (optionValue) {
                        optionTexts.add(optionValue);
                    }
                }

                const addCandidate = (text, { maxLength = 140, allowOption = false, promptLike = false } = {}) => {
                    const value = clean(text);
                    if (!value || value.length > maxLength || seen.has(value)) {
                        return;
                    }
                    if (!allowOption && optionTexts.has(value)) {
                        return;
                    }
                    if (promptLike) {
                        const wordCount = value.split(" ").filter(Boolean).length;
                        const looksPrompt = value.includes("?") || /[:*]$/.test(value) || wordCount >= 2;
                        const looksLikeParagraph = wordCount > 14 && !value.includes("?");
                        if (!looksPrompt || looksLikeParagraph) {
                            return;
                        }
                    }
                    seen.add(value);
                    candidates.push(value);
                };

                const addFromIds = (value) => {
                    const ids = clean(value);
                    if (!ids) {
                        return;
                    }
                    const combined = ids
                        .split(" ")
                        .map((id) => document.getElementById(id))
                        .filter(Boolean)
                        .map((el) => clean(el.innerText || el.textContent))
                        .join(" ");
                    addCandidate(combined, { promptLike: true });
                };

                const scanPreviousSiblings = (start) => {
                    let sibling = start?.previousElementSibling || null;
                    for (let index = 0; sibling && index < 4; index += 1) {
                        const isControl = sibling.matches?.("input, select, textarea, option, button");
                        const containsControls = sibling.querySelector("input, select, textarea, option, button");
                        if (!isControl && !containsControls) {
                            addCandidate(sibling.innerText || sibling.textContent, { promptLike: true });
                        }
                        const nested = sibling.querySelectorAll("label, legend, span, p, div, strong, h1, h2, h3, h4, h5, h6");
                        for (const item of nested) {
                            if (item.contains(node) || item.querySelector("input, select, textarea, option, button")) {
                                continue;
                            }
                            addCandidate(item.innerText || item.textContent, { promptLike: true });
                        }
                        sibling = sibling.previousElementSibling;
                    }
                };

                const scanContainer = (container) => {
                    if (!container) {
                        return;
                    }
                    addFromIds(container.getAttribute("aria-labelledby"));
                    addCandidate(container.getAttribute("aria-label"), { promptLike: true });
                    const legend = container.querySelector("legend");
                    if (legend) {
                        addCandidate(legend.innerText || legend.textContent, { promptLike: true });
                    }
                    const promptNodes = container.querySelectorAll(
                        '[role="heading"], h1, h2, h3, h4, h5, h6, .question, .field-label, .form-label, label, p, span, div'
                    );
                    for (const item of promptNodes) {
                        if (item.contains(node) || item.querySelector("input, select, textarea")) {
                            continue;
                        }
                        addCandidate(item.innerText || item.textContent, { promptLike: true });
                    }
                };

                addFromIds(node.getAttribute("aria-labelledby"));

                const groupContainers = [
                    node.closest("fieldset"),
                    node.closest('[role="radiogroup"]'),
                    node.closest('[role="group"]'),
                    node.closest('[aria-labelledby]'),
                    node.closest('.field, .form-group, .form-field, .question, .control, .awsui-form-field, .awsui-radio-group'),
                ].filter(Boolean);

                for (const container of groupContainers) {
                    scanPreviousSiblings(container);
                    scanContainer(container);
                }

                let cursor = node.closest("label") || node.parentElement;
                for (let depth = 0; cursor && depth < 5; depth += 1) {
                    scanPreviousSiblings(cursor);
                    scanContainer(cursor);
                    cursor = cursor.parentElement;
                }

                if (!candidates.length) {
                    addCandidate(getLabelText(node), { allowOption: true, maxLength: 160 });
                }

                if (!candidates.length) {
                    addCandidate(humanize(node.getAttribute("name")), { allowOption: true, maxLength: 80 });
                }

                return candidates[0] || "";
            }
            """
        )

        question = re.sub(r"\s+", " ", question or "").strip()
        return question[:200]

    def _question_matches_group_option(self, element, question: str) -> bool:
        return bool(
            element.evaluate(
                """
                (node, questionText) => {
                    const clean = (text) => (text || "").replace(/\s+/g, " ").trim().toLowerCase();
                    const inputType = clean(node.getAttribute("type"));
                    const groupName = clean(node.getAttribute("name"));

                    const getLabelText = (target) => {
                        if (!target) {
                            return "";
                        }
                        const ariaLabel = clean(target.getAttribute("aria-label"));
                        if (ariaLabel) {
                            return ariaLabel;
                        }
                        if (target.id) {
                            const linkedLabel = document.querySelector(`label[for="${target.id}"]`);
                            if (linkedLabel) {
                                return clean(linkedLabel.innerText || linkedLabel.textContent);
                            }
                        }
                        const wrapperLabel = target.closest("label");
                        if (wrapperLabel) {
                            return clean(wrapperLabel.innerText || wrapperLabel.textContent);
                        }
                        return clean(target.value);
                    };

                    const peers = groupName
                        ? Array.from(document.querySelectorAll(`input[type="${inputType}"]`)).filter(
                            (item) => clean(item.getAttribute("name")) === groupName
                        )
                        : [node];
                    const optionTexts = new Set();
                    for (const peer of peers.length ? peers : [node]) {
                        const optionLabel = getLabelText(peer);
                        if (optionLabel) {
                            optionTexts.add(optionLabel);
                        }
                        const optionValue = clean(peer.value);
                        if (optionValue) {
                            optionTexts.add(optionValue);
                        }
                    }
                    return optionTexts.has(clean(questionText));
                }
                """,
                question,
            )
        )

    def _get_answer(self, field: dict[str, Any]) -> str | None:
        question = field["question"]
        tag_name = field["tag_name"]
        input_type = field["input_type"]
        normalized_question = self._field_search_text(field)

        if tag_name == "select":
            return self._get_option_answer(field, self._get_select_options(field["element"]))

        if input_type == "radio":
            return self._get_option_answer(field, self._get_radio_options(field))

        if input_type == "checkbox":
            return self._get_checkbox_answer(field)

        profile_answer = self._answer_from_profile(question, field)
        if profile_answer:
            profile_answer = self._normalize_answer_for_field(field, profile_answer)
        if profile_answer:
            self.logger.info("Using deterministic answer from profile.")
            print("Using deterministic answer from profile.")
            self._remember_answer(question, profile_answer)
            return profile_answer

        cached_answer = self.memory.get(question)
        if cached_answer and not self._is_vague_question(field):
            cached_answer = self._normalize_answer_for_field(field, cached_answer)
            if self._can_use_cached_text_answer(field, cached_answer):
                self.logger.info("Using saved answer from memory.")
                print("Using saved answer from memory.")
                return cached_answer
            self.logger.info("Ignoring saved answer because it does not look safe for this field.")
            print("Ignoring saved answer because it does not look safe for this field.")

        if self._is_profile_only_field(normalized_question):
            self.logger.info("Leaving profile-only field blank because value is missing from profile.")
            print("Leaving profile-only field blank because the value is missing from profile.")
            return None

        if self._is_vague_question(field):
            self.logger.info("Skipping vague question.")
            return None

        context = self._build_llm_context(normalized_question)
        if not self._has_llm_context(context):
            self.logger.info("No LLM context found, skipping generation.")
            return None

        self.logger.info("Prepared LLM context: %s", self._context_overview(context))
        self.logger.info("Generating answer with Ollama.")
        print("Generating answer with Ollama.")
        answer = self.ollama_client.generate_answer(question, context)
        answer = self._normalize_answer_for_field(field, answer)
        if not answer or self._looks_like_non_answer(answer):
            self.logger.info("Ollama returned a non-answer, skipping.")
            return None

        self._remember_answer(question, answer)
        return answer

    def _answer_from_profile(self, question: str, field: dict[str, Any] | None = None) -> str | None:
        normalized_question = self._field_search_text(field, question)
        question_words = set(normalized_question.split())
        personal_info = self.profile.get("personal_info", {})
        education = self._get_primary_education()
        skills = self.profile.get("skills", {})
        work_preferences = self.profile.get("work_preferences", {})
        common_answers = self.profile.get("common_answers", {})
        compensation = self.profile.get("compensation", {})
        legal = self.profile.get("legal", {})
        profiles = self.profile.get("profiles", {})
        experience = self._get_experience_entries()

        full_name = personal_info.get("name") or personal_info.get("full_name")
        derived_first_name, derived_middle_name, derived_last_name = self._split_name(full_name or "")
        first_name = personal_info.get("first_name") or derived_first_name
        middle_name = personal_info.get("middle_name") or derived_middle_name
        last_name = personal_info.get("last_name") or derived_last_name
        address = self._get_address_info(personal_info)
        city = address.get("city")
        state = address.get("state")
        country = address.get("country")
        postal_code = address.get("postal_code")
        address_line1, address_line2 = self._resolve_address_lines_for_page(personal_info)

        if self._contains_term(normalized_question, "email"):
            return personal_info.get("email")
        if self._contains_any_term(
            normalized_question, ["phone", "mobile", "contact number", "phone number", "telephone"]
        ):
            return personal_info.get("phone")
        if self._contains_term(normalized_question, "linkedin"):
            return personal_info.get("linkedin") or profiles.get("linkedin")
        if self._contains_term(normalized_question, "github"):
            return personal_info.get("github") or profiles.get("github")
        if self._contains_any_term(normalized_question, ["portfolio", "website", "personal site"]):
            return (
                personal_info.get("portfolio")
                or personal_info.get("website")
                or profiles.get("portfolio")
                or personal_info.get("github")
                or profiles.get("github")
            )
        if self._contains_any_term(normalized_question, ["first name", "given name", "forename"]):
            return first_name
        if self._contains_any_term(normalized_question, ["middle name", "middle initial"]):
            return middle_name
        if self._contains_any_term(normalized_question, ["last name", "family name", "surname"]):
            return last_name
        if normalized_question == "name" or self._contains_term(normalized_question, "full name"):
            return full_name
        if self._contains_any_term(normalized_question, ["date of birth", "birth date", "dob"]):
            return personal_info.get("date_of_birth") or common_answers.get("date_of_birth")
        if "relocation" in question_words or "relocate" in question_words:
            return work_preferences.get("relocation")
        if "nationality" in question_words:
            return personal_info.get("nationality") or country
        if "country" in question_words or "region" in question_words:
            return country
        if "state" in question_words or "province" in question_words:
            return state
        if "city" in question_words:
            return city
        if self._contains_any_term(normalized_question, ["postal code", "zip code", "zipcode", "pin code", "pincode"]):
            return postal_code
        if self._contains_any_term(normalized_question, ["address line 1", "street address", "street line 1", "address1"]):
            return address_line1
        if self._contains_any_term(normalized_question, ["address line 2", "apartment", "suite", "unit", "address2"]):
            return address_line2
        if (
            "location" in question_words
            or self._contains_term(normalized_question, "current location")
        ):
            return personal_info.get("location")
        if "address" in question_words:
            return address_line1 or personal_info.get("location")

        if self._contains_any_term(
            normalized_question, ["legally authorized", "authorized to work", "work authorized", "eligible to work"]
        ):
            return self._resolve_work_authorization_answer(normalized_question, legal, common_answers, country)
        if self._contains_any_term(normalized_question, ["sponsorship", "visa", "require sponsorship"]):
            return self._resolve_sponsorship_answer(normalized_question, legal, common_answers)
        if self._contains_term(normalized_question, "gender"):
            return common_answers.get("gender") or personal_info.get("gender")
        if self._contains_term(normalized_question, "pronoun"):
            return common_answers.get("pronouns") or personal_info.get("pronouns")
        if self._contains_term(normalized_question, "veteran"):
            return common_answers.get("veteran_status")
        if self._contains_term(normalized_question, "disability"):
            return common_answers.get("disability_status")
        if self._contains_any_term(normalized_question, ["ethnicity", "race"]):
            return common_answers.get("ethnicity")
        if self._contains_any_term(normalized_question, ["notice period", "joining", "start date"]):
            return (
                common_answers.get("start_date")
                or common_answers.get("availability_date")
                or common_answers.get("notice_period")
                or compensation.get("joining_availability")
                or compensation.get("notice_period")
            )
        if self._contains_any_term(
            normalized_question, ["years of experience", "year of experience", "total experience"]
        ):
            return (
                common_answers.get("years_of_experience")
                or self.profile.get("experience", {}).get("relevant_experience_ai_ml")
                or self.profile.get("experience", {}).get("total_experience")
            )
        if self._contains_any_term(normalized_question, ["current ctc", "current salary", "current compensation"]):
            return common_answers.get("current_ctc") or compensation.get("current_ctc")
        if self._contains_any_term(
            normalized_question, [
                "expected ctc",
                "expected salary",
                "salary expectation",
                "expected compensation",
            ]
        ):
            return common_answers.get("expected_ctc") or compensation.get("expected_ctc")
        if self._contains_any_term(
            normalized_question, [
                "why are you applying",
                "reason for applying",
                "why do you want",
                "why this role",
                "why this company",
            ]
        ):
            return common_answers.get("reason_for_applying") or common_answers.get("tell_me_about_yourself")

        if self._contains_any_term(normalized_question, ["degree", "qualification", "highest education"]):
            degree = education.get("degree")
            field_name = education.get("field")
            if degree and field_name:
                return f"{degree} in {field_name}"
            return degree or field_name
        if self._contains_any_term(normalized_question, ["college", "university", "institution", "school"]):
            return education.get("institution")
        if self._contains_any_term(
            normalized_question, ["graduation", "graduate", "passout", "expected graduation"]
        ):
            if self._contains_any_term(normalized_question, ["month", "date"]):
                return (
                    education.get("expected_graduation_date")
                    or education.get("expected_graduation_month")
                    or education.get("expected_graduation")
                )
            return (
                education.get("expected_graduation_year")
                or education.get("expected_graduation")
                or education.get("expected_graduation_date")
            )
        if self._contains_any_term(normalized_question, ["cgpa", "gpa"]):
            return education.get("cgpa")

        if self._contains_any_term(normalized_question, ["skills", "technologies", "tech stack", "tools"]):
            return self._join_items(
                skills.get("languages", [])
                + skills.get("frameworks", [])
                + skills.get("tools", [])
            )
        if self._contains_any_term(normalized_question, ["preferred role", "role preference"]):
            return self._join_items(work_preferences.get("preferred_roles", []))
        if self._contains_any_term(normalized_question, ["employment type", "job type", "work type"]):
            return self._join_items(work_preferences.get("employment_type", []))
        if self._contains_any_term(normalized_question, ["remote", "on site", "onsite"]):
            return work_preferences.get("remote")

        if experience and self._contains_any_term(normalized_question, ["current company", "present company"]):
            return experience[0].get("company")
        if experience and self._contains_any_term(normalized_question, ["current role", "current designation"]):
            return experience[0].get("role")
        if self._contains_any_term(normalized_question, ["project", "notable work", "highlight"]):
            return self._summarize_projects()
        if self._contains_any_term(normalized_question, ["certification", "certificate", "course"]):
            return self._join_items(self.profile.get("certifications", []))
        if self._contains_any_term(normalized_question, ["research", "publication", "paper"]):
            return self._join_items(self.profile.get("research", []), limit=4)
        if self._contains_any_term(normalized_question, ["patent", "patents"]):
            return self._join_items(self.profile.get("patents", []), limit=4)

        return None

    def _build_llm_context(self, question: str) -> dict[str, Any]:
        normalized_question = self._normalize(question)
        terms = self._expand_question_terms(normalized_question)

        return {
            "question_focus": question,
            "candidate_summary": self._get_candidate_summary(),
            "relevant_experience": self._select_relevant_experience(terms),
            "relevant_projects": self._select_relevant_projects(terms),
            "relevant_skills": self._select_relevant_skills(terms),
            "relevant_achievements": self._select_relevant_achievements(normalized_question),
            "relevant_education": self._select_relevant_education(normalized_question),
            "relevant_preferences": self._select_relevant_preferences(normalized_question),
            "supporting_facts": self._select_supporting_facts(normalized_question),
            "relevant_highlights": self._select_relevant_highlights(terms),
            "relevant_certifications": self._select_relevant_certifications(normalized_question),
            "relevant_research": self._select_relevant_research(normalized_question),
            "recent_form_answers": self._select_recent_form_answers(normalized_question),
        }

    def _expand_question_terms(self, normalized_question: str) -> set[str]:
        question_words = set(normalized_question.split())
        terms = {
            word
            for word in question_words
            if len(word) > 2 and word not in self.QUESTION_STOPWORDS
        }

        if any(
            term in normalized_question
            for term in ["rag", "retrieval", "vector", "langchain", "faiss", "knowledge base"]
        ):
            terms.update({"rag", "retrieval", "vector", "langchain", "faiss", "multi hop"})
        if self._contains_any_term(normalized_question, ["llm", "language model", "gen ai", "generative ai", "nlp"]):
            terms.update({"llm", "language", "nlp", "generative ai", "transformers", "ollama"})
        if any(
            term in normalized_question
            for term in ["computer vision", "vision", "yolo", "opencv", "image", "detection"]
        ):
            terms.update({"computer vision", "vision", "yolo", "opencv", "detection", "jetson"})
        if self._contains_any_term(normalized_question, ["edge", "embedded", "real time"]):
            terms.update({"edge", "real time", "quantized", "jetson"})
        if self._contains_any_term(normalized_question, ["devops", "automation", "multi agent", "agent", "crewai"]):
            terms.update({"devops", "automation", "multi agent", "crewai"})
        if any(
            term in normalized_question
            for term in ["backend", "api", "deployment", "production", "scale", "scalable"]
        ):
            terms.update({"backend", "deployment", "production", "scalable", "monitoring"})

        return terms

    def _select_relevant_experience(self, terms: set[str]) -> list[str]:
        experiences = self._get_experience_entries()
        scored_entries = []
        matched_entries = []

        for index, entry in enumerate(experiences):
            score = self._score_experience_entry(entry, index, terms)
            scored_entry = (score, index, entry)
            scored_entries.append(scored_entry)
            text = self._normalize(
                f"{entry.get('company', '')} {entry.get('role', '')} {' '.join(entry.get('details', []))}"
            )
            if self._matches_terms(text, terms):
                matched_entries.append(scored_entry)

        pool = matched_entries or scored_entries
        pool.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        top_entries = pool[:3] if pool else []
        return [self._format_experience(entry, terms) for _, _, entry in top_entries]

    def _score_experience_entry(self, entry: dict[str, Any], index: int, terms: set[str]) -> int:
        company = entry.get("company", "")
        role = entry.get("role", "")
        details = " ".join(entry.get("details", []))
        text = self._normalize(f"{company} {role} {details}")

        score = max(0, 6 - (index * 2))
        if company == "Renault Group":
            score += 8
        if "ai" in self._normalize(role):
            score += 3

        for term in terms:
            if term in text:
                score += 6

        return score

    def _select_relevant_projects(self, terms: set[str]) -> list[str]:
        projects = self.profile.get("projects", [])
        scored_entries = []
        matched_entries = []

        for index, project in enumerate(projects):
            text = self._normalize(
                f"{project.get('name', '')} {project.get('description', '')}"
            )
            score = max(0, 4 - index)
            for term in terms:
                if term in text:
                    score += 6
            scored_entry = (score, index, project)
            scored_entries.append(scored_entry)
            if self._matches_terms(text, terms):
                matched_entries.append(scored_entry)

        pool = matched_entries or scored_entries
        pool.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        top_entries = pool[:3] if pool else []
        return [self._format_project(project) for _, _, project in top_entries]

    def _select_relevant_skills(self, terms: set[str]) -> list[str]:
        skills = self.profile.get("skills", {})
        candidates = []
        for category in ["languages", "frameworks", "tools", "domains"]:
            for item in skills.get(category, []):
                candidates.append((item, category))

        scored_candidates = []
        available_items = {candidate for candidate, _ in candidates}
        for item, category in candidates:
            normalized_item = self._normalize(item)
            item_words = set(normalized_item.split())
            score = 0
            for term in terms:
                if term in normalized_item:
                    score += 6
                elif len(normalized_item) > 1 and normalized_item in terms:
                    score += 6
                elif term in item_words:
                    score += 6
            if item in self.DEFAULT_SKILL_PRIORITY:
                score += 2
            if category == "domains":
                score += 1
            scored_candidates.append((score, item))

        scored_candidates.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        has_direct_skill_match = any(score >= 6 for score, _ in scored_candidates)
        selected = []
        for score, item in scored_candidates:
            if has_direct_skill_match and score < 6:
                continue
            if score <= 0 and selected:
                continue
            if item not in selected:
                selected.append(item)
            if len(selected) == 8:
                break

        if not selected:
            for item in self.DEFAULT_SKILL_PRIORITY:
                if item in available_items:
                    selected.append(item)
                if len(selected) == 8:
                    break
        else:
            for item in self.DEFAULT_SKILL_PRIORITY:
                if item in available_items and item not in selected:
                    selected.append(item)
                if len(selected) == 8:
                    break

        return selected

    def _select_relevant_achievements(self, normalized_question: str) -> list[str]:
        if not any(
            term in normalized_question
            for term in ["achievement", "award", "grant", "patent", "recognition"]
        ):
            return []
        return self.profile.get("achievements", [])[:2]

    def _select_relevant_education(self, normalized_question: str) -> list[str]:
        education = self._get_primary_education()
        if not education:
            return []

        if not any(
            term in normalized_question
            for term in ["education", "degree", "graduate", "graduation", "college", "university", "gpa", "cgpa"]
        ):
            return []

        parts = [
            education.get("degree"),
            education.get("field"),
            education.get("institution"),
            education.get("expected_graduation"),
            education.get("cgpa"),
        ]
        formatted = " | ".join(part for part in parts if part)
        return [formatted] if formatted else []

    def _select_relevant_preferences(self, normalized_question: str) -> list[str]:
        work_preferences = self.profile.get("work_preferences", {})
        if not work_preferences:
            return []

        preference_terms = ["relocate", "relocation", "remote", "onsite", "on site", "location", "work type"]
        if not any(term in normalized_question for term in preference_terms):
            return []

        preferences = [
            self._join_items(work_preferences.get("preferred_roles", [])),
            self._join_items(work_preferences.get("employment_type", [])),
            work_preferences.get("remote"),
            self._stringify_scalar_answer(work_preferences.get("relocation")),
        ]
        return [item for item in preferences if item]

    def _select_relevant_certifications(self, normalized_question: str) -> list[str]:
        if not any(term in normalized_question for term in ["certification", "certificate", "course", "training"]):
            return []
        return self.profile.get("certifications", [])[:4]

    def _select_relevant_research(self, normalized_question: str) -> list[str]:
        if not any(term in normalized_question for term in ["research", "publication", "paper", "patent"]):
            return []
        return (self.profile.get("research", []) + self.profile.get("patents", []))[:4]

    def _select_supporting_facts(self, normalized_question: str) -> list[str]:
        personal_info = self.profile.get("personal_info", {})
        work_preferences = self.profile.get("work_preferences", {})
        common_answers = self.profile.get("common_answers", {})
        compensation = self.profile.get("compensation", {})
        legal = self.profile.get("legal", {})
        facts: list[str] = []

        if any(term in normalized_question for term in ["location", "relocate", "relocation", "remote"]):
            location = personal_info.get("location")
            if location:
                facts.append(f"Current location: {location}")
            if work_preferences.get("remote"):
                facts.append(f"Work setup preference: {work_preferences['remote']}")
            if work_preferences.get("relocation"):
                facts.append(
                    f"Relocation: {self._stringify_scalar_answer(work_preferences['relocation'])}"
                )

        if any(term in normalized_question for term in ["notice period", "start date", "join", "availability"]):
            for value in [
                common_answers.get("availability_date"),
                common_answers.get("start_date"),
                common_answers.get("notice_period"),
                compensation.get("joining_availability"),
                compensation.get("notice_period"),
            ]:
                if value:
                    facts.append(value)
                    break

        if any(term in normalized_question for term in ["salary", "compensation", "ctc"]):
            for key, value in [
                ("current_ctc", common_answers.get("current_ctc") or compensation.get("current_ctc")),
                ("expected_ctc", common_answers.get("expected_ctc") or compensation.get("expected_ctc")),
            ]:
                if value:
                    facts.append(f"{key.replace('_', ' ').title()}: {value}")

        if any(term in normalized_question for term in ["sponsorship", "authorized", "visa"]):
            authorization = self._resolve_work_authorization_answer(
                normalized_question,
                legal,
                common_answers,
                self._get_address_info(personal_info).get("country"),
            )
            sponsorship = self._resolve_sponsorship_answer(normalized_question, legal, common_answers)
            if authorization:
                facts.append(f"Work authorization: {authorization}")
            if sponsorship:
                facts.append(f"Sponsorship: {sponsorship}")

        return facts[:4]

    def _select_relevant_highlights(self, terms: set[str]) -> list[str]:
        highlights: list[str] = []

        for entry in self._get_experience_entries():
            company = (entry.get("company") or "").strip()
            role = (entry.get("role") or "").strip()
            prefix = " - ".join(part for part in [company, role] if part)
            for detail in entry.get("details", []):
                normalized_detail = self._normalize(detail)
                if terms and not self._matches_terms(normalized_detail, terms):
                    continue
                highlight = f"{prefix}: {detail}" if prefix else detail
                if highlight not in highlights:
                    highlights.append(highlight)
                if len(highlights) == 4:
                    return highlights

        for project in self.profile.get("projects", []):
            description = (project.get("description") or "").strip()
            normalized_description = self._normalize(description)
            if terms and not self._matches_terms(normalized_description, terms):
                continue
            name = (project.get("name") or "").strip()
            highlight = " | ".join(part for part in [name, description] if part)
            if highlight and highlight not in highlights:
                highlights.append(highlight)
            if len(highlights) == 4:
                break

        return highlights

    def _matches_terms(self, text: str, terms: set[str]) -> bool:
        return any(term in text for term in terms)

    def _format_experience(self, entry: dict[str, Any], terms: set[str]) -> str:
        company = entry.get("company", "")
        role = entry.get("role", "")
        duration = entry.get("duration", "")
        details = entry.get("details", [])

        matched_details = [
            detail for detail in details if self._matches_terms(self._normalize(detail), terms)
        ]
        selected_details = matched_details or details[:3]
        details_text = "; ".join(selected_details[:3])

        parts = [part for part in [company, role, duration, details_text] if part]
        return " | ".join(parts)

    def _format_project(self, project: dict[str, Any]) -> str:
        name = project.get("name", "")
        description = project.get("description", "")
        parts = [part for part in [name, description] if part]
        return " | ".join(parts)

    def _fill_field(self, field: dict[str, Any], answer: str) -> None:
        element = field["element"]
        tag_name = field["tag_name"]
        input_type = field["input_type"]

        element.scroll_into_view_if_needed()

        if tag_name == "select":
            if not answer:
                print("Leaving select unchanged.")
                return
            self._fill_select(element, answer)
            return

        if input_type == "checkbox":
            self._fill_checkbox(element, answer)
            return

        if input_type == "radio":
            if not answer:
                print("Leaving radio group unchanged.")
                return
            self._fill_radio_group(field, answer)
            return

        if not answer:
            print("Leaving text field blank.")
            return

        self._fill_text_field(element, answer)

    def _fill_text_field(self, element, answer: str) -> None:
        self._focus_element(element)

        try:
            element.fill(answer, timeout=5000)
        except Exception:
            pass

        if self._read_text_value(element) == answer:
            return

        element.evaluate(
            """
            (node, value) => {
                const tagName = node.tagName.toLowerCase();
                const prototype = tagName === "textarea"
                    ? HTMLTextAreaElement.prototype
                    : HTMLInputElement.prototype;
                const descriptor = Object.getOwnPropertyDescriptor(prototype, "value");
                if (descriptor && descriptor.set) {
                    descriptor.set.call(node, value);
                } else {
                    node.value = value;
                }
                node.dispatchEvent(new Event("input", { bubbles: true }));
                node.dispatchEvent(new Event("change", { bubbles: true }));
                node.dispatchEvent(new Event("blur", { bubbles: true }));
            }
            """,
            answer,
        )

        if self._read_text_value(element) == answer:
            return

        try:
            element.click(force=True, timeout=3000)
            element.press("Control+A", timeout=3000)
            element.type(answer, delay=10, timeout=8000)
        except Exception:
            pass

        current_value = self._read_text_value(element)
        if current_value != answer:
            raise RuntimeError(f"Field value did not update. Current value: {current_value!r}")

    def _fill_select(self, element, answer: str) -> None:
        options = self._get_select_options(element)

        if not options:
            print("No select options found.")
            return

        best_option = self._choose_best_option(answer, options)
        if not best_option:
            print("No matching option found for select field.")
            return

        print(f"Selected option: {best_option['label']}")

        try:
            if best_option["value"]:
                element.select_option(best_option["value"], timeout=5000)
            else:
                element.select_option(label=best_option["label"], timeout=5000)
        except Exception:
            pass

        if self._select_has_value(element, best_option):
            return

        element.evaluate(
            """
            (node, option) => {
                const target = Array.from(node.options).find((item) =>
                    (option.value && item.value === option.value) ||
                    ((item.textContent || "").trim() === option.label)
                );
                if (!target) {
                    return;
                }
                target.selected = true;
                node.dispatchEvent(new Event("input", { bubbles: true }));
                node.dispatchEvent(new Event("change", { bubbles: true }));
                node.dispatchEvent(new Event("blur", { bubbles: true }));
            }
            """,
            {"value": best_option["value"], "label": best_option["label"]},
        )

        if not self._select_has_value(element, best_option):
            raise RuntimeError("Select value did not update after interaction.")

    def _fill_checkbox(self, element, answer: str) -> None:
        should_check = self._coerce_bool_answer(answer)
        if should_check is None:
            print("Checkbox answer was not a clear yes/no; leaving unchanged.")
            return

        try:
            if should_check:
                print("Checking checkbox.")
                element.check(force=True, timeout=5000)
            else:
                print("Leaving checkbox unchecked.")
                element.uncheck(force=True, timeout=5000)
        except Exception:
            pass

        if element.is_checked() == should_check:
            return

        element.evaluate(
            """
            (node, checked) => {
                node.checked = checked;
                node.dispatchEvent(new Event("input", { bubbles: true }));
                node.dispatchEvent(new Event("change", { bubbles: true }));
                node.dispatchEvent(new MouseEvent("click", { bubbles: true }));
            }
            """,
            should_check,
        )

        if element.is_checked() != should_check:
            raise RuntimeError("Checkbox state did not update after interaction.")

    def _fill_radio_group(self, field: dict[str, Any], answer: str) -> None:
        options = self._get_radio_options(field)
        best_option = self._choose_best_option(answer, options)
        if not best_option:
            print("No matching radio option found.")
            return

        print(f"Selected radio option: {best_option['label']}")

        try:
            best_option["element"].check(force=True, timeout=5000)
        except Exception:
            pass

        if best_option["element"].is_checked():
            return

        best_option["element"].evaluate(
            """
            (node) => {
                node.checked = true;
                node.dispatchEvent(new Event("input", { bubbles: true }));
                node.dispatchEvent(new Event("change", { bubbles: true }));
                node.dispatchEvent(new MouseEvent("click", { bubbles: true }));
            }
            """
        )

        if not best_option["element"].is_checked():
            raise RuntimeError("Radio selection did not update after interaction.")

    def _get_select_options(self, element) -> list[dict[str, Any]]:
        return element.evaluate(
            """
            (node) => Array.from(node.options).map((option) => ({
                value: option.value,
                label: (option.textContent || "").trim(),
                disabled: Boolean(option.disabled),
            }))
            """
        )

    def _get_radio_options(self, field: dict[str, Any]) -> list[dict[str, Any]]:
        group_name = field.get("group_name")
        radios = self.page.query_selector_all('input[type="radio"]')
        group_radios = []

        for radio in radios:
            radio_name = (radio.get_attribute("name") or "").strip()
            if group_name and radio_name != group_name:
                continue
            if not group_name and self._get_question(radio) != field["question"]:
                continue
            group_radios.append(radio)

        options = []
        for radio in group_radios:
            label = radio.evaluate(
                """
                (node) => {
                    const clean = (text) => (text || "").replace(/\s+/g, " ").trim();
                    const ariaLabel = clean(node.getAttribute("aria-label"));
                    if (ariaLabel) return ariaLabel;

                    if (node.id) {
                        const label = document.querySelector(`label[for="${node.id}"]`);
                        if (label) return clean(label.innerText || label.textContent);
                    }

                    const wrapperLabel = node.closest("label");
                    if (wrapperLabel) return clean(wrapperLabel.innerText || wrapperLabel.textContent);

                    const nextText = clean(node.nextElementSibling?.innerText || node.nextElementSibling?.textContent);
                    if (nextText) return nextText;

                    return clean(node.value);
                }
                """
            )
            options.append(
                {
                    "label": label,
                    "value": (radio.get_attribute("value") or "").strip(),
                    "disabled": radio.is_disabled(),
                    "element": radio,
                }
            )

        return options

    def _get_option_answer(self, field: dict[str, Any], options: list[dict[str, Any]]) -> str | None:
        question = field["question"]
        normalized_question = self._field_search_text(field)
        available_options = [option for option in options if not option.get("disabled")]
        if not available_options:
            return None

        profile_answer = self._answer_from_profile(question, field)
        profile_answer = self._normalize_answer_for_field(field, profile_answer)
        if profile_answer and self._choose_best_option(profile_answer, available_options):
            print("Using deterministic option from profile.")
            selected = self._choose_best_option(profile_answer, available_options)
            concise_answer = selected["label"] or selected["value"]
            self._remember_answer(question, concise_answer)
            return concise_answer

        cached_answer = self.memory.get(question)
        if cached_answer:
            if self._choose_best_option(cached_answer, available_options):
                print("Using saved option from memory.")
                return cached_answer
            print("Ignoring saved option because it does not match the current choices.")

        if self._is_profile_only_field(normalized_question):
            print("Leaving profile-only option field unchanged because the value is missing from profile.")
            return None

        default_no = self._default_ambiguous_binary_option(field, available_options)
        if default_no:
            self.logger.info("Defaulting ambiguous yes/no option to No.")
            print("Defaulting ambiguous yes/no option to No.")
            self._remember_answer(question, default_no)
            return default_no

        context = self._build_llm_context(normalized_question)
        self.logger.info("Prepared option-selection context: %s", self._context_overview(context))
        print("Choosing from live options with Ollama.")
        choice = self.ollama_client.choose_option(question, available_options, context)
        if not choice:
            return None

        selected = self._choose_best_option(choice, available_options)
        if not selected:
            return None

        concise_answer = selected["label"] or selected["value"]
        self._remember_answer(question, concise_answer)
        return concise_answer

    def _get_checkbox_answer(self, field: dict[str, Any]) -> str | None:
        question = field["question"]
        cached_answer = self.memory.get(question)
        cached_choice = self._coerce_bool_answer(cached_answer) if cached_answer else None
        if cached_choice is not None:
            print("Using saved checkbox answer from memory.")
            return "Yes" if cached_choice else "No"

        profile_answer = self._answer_from_profile(question, field)
        profile_choice = self._coerce_bool_answer(profile_answer)
        if profile_choice is not None:
            print("Using deterministic checkbox answer from profile.")
            concise_answer = "Yes" if profile_choice else "No"
            self._remember_answer(question, concise_answer)
            return concise_answer

        normalized_question = self._field_search_text(field)
        if any(
            term in normalized_question
            for term in ["agree", "consent", "accept", "authorize", "privacy", "terms", "certify"]
        ):
            self._remember_answer(question, "Yes")
            return "Yes"

        if self._contains_any_term(normalized_question, ["newsletter", "marketing", "updates", "promotions"]):
            self._remember_answer(question, "No")
            return "No"

        if self._should_default_no_for_checkbox(field):
            self._remember_answer(question, "No")
            return "No"

        context = self._build_llm_context(normalized_question)
        print("Choosing yes/no for checkbox with Ollama.")
        choice = self.ollama_client.choose_option(
            question,
            [{"label": "Yes", "value": "yes"}, {"label": "No", "value": "no"}],
            context,
        )
        bool_choice = self._coerce_bool_answer(choice)
        if bool_choice is None:
            return None

        concise_answer = "Yes" if bool_choice else "No"
        self._remember_answer(question, concise_answer)
        return concise_answer

    def _choose_best_option(self, answer: str, options: list[dict[str, Any]]) -> dict[str, Any] | None:
        normalized_answer = self._normalize(answer)
        if not normalized_answer:
            return None

        best_option = None
        best_score = 0
        answer_words = set(normalized_answer.split())

        for option in options:
            if option.get("disabled"):
                continue

            label = option.get("label", "")
            value = option.get("value", "")
            if not label and not value:
                continue

            normalized_label = self._normalize(label)
            normalized_value = self._normalize(value)

            if normalized_label == normalized_answer or normalized_value == normalized_answer:
                return option

            score = 0
            option_words = set((normalized_label or normalized_value).split())

            if option_words and answer_words:
                score += len(option_words & answer_words) * 4

            if normalized_label and normalized_answer in normalized_label:
                score += 3
            if normalized_value and normalized_answer in normalized_value:
                score += 3
            if normalized_label and normalized_label in normalized_answer:
                score += 2
            if normalized_value and normalized_value in normalized_answer:
                score += 2

            truthy_match = normalized_answer in self.AFFIRMATIVE_ANSWERS and (
                normalized_label in self.AFFIRMATIVE_ANSWERS or normalized_value in self.AFFIRMATIVE_ANSWERS
            )
            falsy_match = normalized_answer in self.NEGATIVE_ANSWERS and (
                normalized_label in self.NEGATIVE_ANSWERS or normalized_value in self.NEGATIVE_ANSWERS
            )
            if truthy_match or falsy_match:
                score += 8

            if score > best_score:
                best_score = score
                best_option = option

        if best_score <= 0:
            return None

        return best_option

    def _join_items(self, items: list[str], limit: int = 8) -> str | None:
        cleaned_items = [item.strip() for item in items if item and item.strip()]
        if not cleaned_items:
            return None
        return ", ".join(cleaned_items[:limit])

    def _summarize_projects(self) -> str | None:
        projects = self.profile.get("projects", [])
        if not projects:
            return None

        highlights = []
        for project in projects[:2]:
            name = (project.get("name") or "").strip()
            description = (project.get("description") or "").strip()
            if name and description:
                highlights.append(f"{name}: {description}")
            elif name:
                highlights.append(name)

        if not highlights:
            return None

        return " | ".join(highlights)

    def _normalize(self, text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()

    def _humanize_identifier(self, text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[_-]+", " ", text or "")).strip()

    def _split_name(self, name: str) -> tuple[str | None, str | None, str | None]:
        parts = [part.strip() for part in (name or "").split() if part.strip()]
        if not parts:
            return None, None, None
        if len(parts) == 1:
            return parts[0], None, None
        if len(parts) == 2:
            return parts[0], None, parts[1]
        return parts[0], " ".join(parts[1:-1]) or None, parts[-1]

    def _get_candidate_summary(self) -> str:
        return (
            self.profile.get("experience_summary")
            or self.profile.get("common_answers", {}).get("tell_me_about_yourself", "")
        )

    def _get_primary_education(self) -> dict[str, Any]:
        education = self.profile.get("education", {})
        if not isinstance(education, dict):
            return {}
        undergraduate = education.get("undergraduate")
        if isinstance(undergraduate, dict):
            return undergraduate
        return education

    def _get_experience_entries(self) -> list[dict[str, Any]]:
        experience = self.profile.get("experience", [])
        if isinstance(experience, dict):
            roles = experience.get("roles", [])
            return [entry for entry in roles if isinstance(entry, dict)]
        if isinstance(experience, list):
            return [entry for entry in experience if isinstance(entry, dict)]
        return []

    def _resolve_address_lines_for_page(self, personal_info: dict[str, Any]) -> tuple[str | None, str | None]:
        address = self._get_address_info(personal_info)
        line1 = address.get("line1")
        line2 = address.get("line2")

        if line1 and line2:
            return line1, line2

        full_address = (
            personal_info.get("address", {}).get("full")
            if isinstance(personal_info.get("address"), dict)
            else None
        ) or (
            personal_info.get("current_address", {}).get("full")
            if isinstance(personal_info.get("current_address"), dict)
            else None
        ) or personal_info.get("full_address")

        derived_line1, derived_line2 = self._derive_address_lines_from_full(
            full_address,
            address.get("city"),
            address.get("state"),
            address.get("country"),
            address.get("postal_code"),
        )

        if not line1:
            line1 = derived_line1
        if not line2 and self._page_has_address_line2():
            line2 = derived_line2

        max_length = self._get_address_line1_max_length()
        if self._page_has_address_line2() and max_length and line1 and len(line1) > max_length:
            line1, line2 = self._split_text_for_limit(line1, line2, max_length)

        return line1, line2

    def _get_address_info(self, personal_info: dict[str, Any]) -> dict[str, str | None]:
        address = personal_info.get("address", {})
        if not isinstance(address, dict):
            address = {}
        current_address = personal_info.get("current_address", {})
        if not isinstance(current_address, dict):
            current_address = {}

        city, state, country = self._parse_location(personal_info.get("location", ""))
        address_city = address.get("city") or current_address.get("city") or personal_info.get("city") or city
        address_state = address.get("state") or current_address.get("state") or personal_info.get("state") or state
        address_country = (
            address.get("country")
            or current_address.get("country")
            or personal_info.get("country")
            or country
        )
        postal_code = (
            address.get("postal_code")
            or address.get("pincode")
            or current_address.get("postal_code")
            or current_address.get("pincode")
            or personal_info.get("postal_code")
            or personal_info.get("zip_code")
            or personal_info.get("pincode")
        )
        line1 = (
            address.get("line1")
            or current_address.get("line1")
            or personal_info.get("address_line1")
            or personal_info.get("street_address")
        )
        if not line1:
            full_address = address.get("full") or current_address.get("full") or personal_info.get("full_address")
            line1 = self._derive_address_line1(full_address, address_city, address_state, address_country, postal_code)

        return {
            "line1": line1,
            "line2": address.get("line2") or current_address.get("line2") or personal_info.get("address_line2"),
            "city": address_city,
            "state": address_state,
            "country": address_country,
            "postal_code": postal_code,
        }

    def _derive_address_line1(
        self,
        full_address: str | None,
        city: str | None,
        state: str | None,
        country: str | None,
        postal_code: str | None,
    ) -> str | None:
        if not full_address:
            return None

        parts = [part.strip() for part in str(full_address).split(",") if part.strip()]
        if not parts:
            return str(full_address).strip() or None

        removable = {
            self._normalize(city),
            self._normalize(state),
            self._normalize(country),
        }
        removable.discard("")
        postal_normalized = self._normalize(postal_code or "")

        while parts:
            normalized_tail = self._normalize(parts[-1])
            if normalized_tail in removable:
                parts.pop()
                continue
            if postal_normalized and postal_normalized in normalized_tail:
                parts.pop()
                continue
            if any(value and value in normalized_tail for value in removable):
                parts.pop()
                continue
            break

        return ", ".join(parts).strip() or str(full_address).strip() or None

    def _derive_address_lines_from_full(
        self,
        full_address: str | None,
        city: str | None,
        state: str | None,
        country: str | None,
        postal_code: str | None,
    ) -> tuple[str | None, str | None]:
        cleaned_address = self._derive_address_line1(full_address, city, state, country, postal_code)
        if not cleaned_address:
            return None, None

        parts = [part.strip() for part in cleaned_address.split(",") if part.strip()]
        if len(parts) <= 1:
            return cleaned_address, None

        return parts[0], ", ".join(parts[1:]).strip() or None

    def _page_has_address_line2(self) -> bool:
        return any(
            self._contains_any_term(
                self._field_search_text(field),
                ["address line 2", "apartment", "suite", "unit", "address2"],
            )
            for field in self.active_fields
        )

    def _get_address_line1_max_length(self) -> int | None:
        for field in self.active_fields:
            if self._contains_any_term(
                self._field_search_text(field),
                ["address line 1", "street address", "street line 1", "address1"],
            ):
                return field.get("max_length")
        return None

    def _split_text_for_limit(
        self,
        primary_text: str | None,
        secondary_text: str | None,
        limit: int,
    ) -> tuple[str | None, str | None]:
        primary = (primary_text or "").strip()
        secondary = (secondary_text or "").strip()
        if not primary or len(primary) <= limit:
            return primary or None, secondary or None

        split_at = primary.rfind(",", 0, limit + 1)
        if split_at < max(8, limit // 2):
            split_at = primary.rfind(" ", 0, limit + 1)
        if split_at < max(8, limit // 2):
            split_at = limit

        head = primary[:split_at].rstrip(", ").strip()
        tail = primary[split_at:].lstrip(", ").strip()
        remainder = ", ".join(part for part in [tail, secondary] if part)
        return head or primary[:limit].strip(), remainder or None

    def _parse_location(self, location: str) -> tuple[str | None, str | None, str | None]:
        parts = [part.strip() for part in (location or "").split(",") if part.strip()]
        city = parts[0] if len(parts) >= 1 else None
        state = parts[1] if len(parts) >= 2 else None
        country = parts[-1] if len(parts) >= 1 else None
        return city, state, country

    def _field_search_text(self, field: dict[str, Any] | None, question: str | None = None) -> str:
        pieces = [question or ""]
        if field:
            pieces.extend(
                [
                    field.get("question", ""),
                    self._humanize_identifier(field.get("name", "")),
                    self._humanize_identifier(field.get("field_id", "")),
                    field.get("placeholder", ""),
                    field.get("autocomplete", ""),
                ]
            )
        return self._normalize(" ".join(piece for piece in pieces if piece))

    def _contains_term(self, normalized_text: str, term: str) -> bool:
        normalized_term = self._normalize(term)
        if not normalized_term:
            return False
        return f" {normalized_term} " in f" {normalized_text} "

    def _contains_any_term(self, normalized_text: str, terms: list[str]) -> bool:
        return any(self._contains_term(normalized_text, term) for term in terms)

    def _resolve_work_authorization_answer(
        self,
        normalized_question: str,
        legal: dict[str, Any],
        common_answers: dict[str, Any],
        country: str | None,
    ) -> str | None:
        direct_answer = common_answers.get("work_authorized")
        if direct_answer:
            return direct_answer

        if any(term in normalized_question for term in ["united states", " u s ", " usa ", "us "]):
            if legal.get("authorized_to_work_us") is not None:
                return legal.get("authorized_to_work_us")
            return None

        if any(term in normalized_question for term in ["india", "indian"]):
            if legal.get("authorized_to_work_india") is not None:
                return legal.get("authorized_to_work_india")
            return None

        if legal.get("authorized_to_work_india") is not None and self._normalize(country or "") == "india":
            return legal.get("authorized_to_work_india")

        return None

    def _resolve_sponsorship_answer(
        self,
        normalized_question: str,
        legal: dict[str, Any],
        common_answers: dict[str, Any],
    ) -> str | None:
        direct_answer = common_answers.get("sponsorship_required")
        if direct_answer:
            return direct_answer

        if any(term in normalized_question for term in ["future", "now or in the future"]):
            if legal.get("future_sponsorship_required") is not None:
                return legal.get("future_sponsorship_required")

        if legal.get("requires_sponsorship") is not None:
            return legal.get("requires_sponsorship")

        return None

    def _is_profile_only_field(self, normalized_question: str) -> bool:
        profile_only_terms = [
            "first name",
            "given name",
            "forename",
            "middle name",
            "middle initial",
            "last name",
            "family name",
            "surname",
            "full name",
            "email",
            "phone",
            "mobile",
            "telephone",
            "contact number",
            "linkedin",
            "github",
            "portfolio url",
            "portfolio website",
            "website",
            "personal site",
            "address line 1",
            "address line 2",
            "street address",
            "street line 1",
            "street line 2",
            "apartment",
            "suite",
            "unit",
            "city",
            "state",
            "province",
            "country region",
            "country",
            "nationality",
            "postal code",
            "zip code",
            "zipcode",
            "pin code",
            "pincode",
            "date of birth",
            "birth date",
            "dob",
            "gender",
            "pronoun",
            "veteran",
            "disability",
            "ethnicity",
            "race",
            "legally authorized",
            "authorized to work",
            "work authorized",
            "eligible to work",
            "sponsorship",
            "visa",
            "college",
            "university",
            "institution",
            "school",
            "degree",
            "qualification",
            "graduation",
            "graduate",
            "passout",
            "expected graduation",
            "cgpa",
            "gpa",
            "current company",
            "present company",
            "current role",
            "current designation",
        ]
        return self._contains_any_term(normalized_question, profile_only_terms)

    def _should_leave_blank(self, field: dict[str, Any]) -> bool:
        normalized_question = self._field_search_text(field)
        return any(pattern in normalized_question for pattern in self.LEAVE_BLANK_PATTERNS)

    def _should_skip_field(self, field: dict[str, Any]) -> bool:
        normalized_question = self._field_search_text(field)
        input_type = field.get("input_type", "")
        autocomplete = field.get("autocomplete", "")

        if input_type in self.SKIP_INPUT_TYPES:
            return True

        if autocomplete in self.SKIP_AUTOCOMPLETE_VALUES:
            return True

        return any(pattern in normalized_question for pattern in self.SKIP_QUESTION_PATTERNS)

    def _is_vague_question(self, field: dict[str, Any]) -> bool:
        normalized_question = self._field_search_text(field)
        if len(normalized_question.split()) <= 1:
            return True

        if any(pattern in normalized_question for pattern in self.SKIP_QUESTION_PATTERNS):
            return True

        if any(pattern in normalized_question for pattern in self.LEAVE_BLANK_PATTERNS):
            return True

        return False

    def _has_llm_context(self, context: dict[str, Any]) -> bool:
        return any(
            context.get(key)
            for key in [
                "candidate_summary",
                "relevant_experience",
                "relevant_projects",
                "relevant_skills",
                "relevant_achievements",
                "relevant_education",
                "relevant_preferences",
                "supporting_facts",
                "relevant_highlights",
                "relevant_certifications",
                "relevant_research",
            ]
        )

    def _context_overview(self, context: dict[str, Any]) -> str:
        return (
            f"summary={'yes' if context.get('candidate_summary') else 'no'}, "
            f"experience={len(context.get('relevant_experience', []))}, "
            f"projects={len(context.get('relevant_projects', []))}, "
            f"skills={len(context.get('relevant_skills', []))}, "
            f"highlights={len(context.get('relevant_highlights', []))}, "
            f"education={len(context.get('relevant_education', []))}, "
            f"supporting_facts={len(context.get('supporting_facts', []))}, "
            f"certifications={len(context.get('relevant_certifications', []))}, "
            f"research={len(context.get('relevant_research', []))}, "
            f"recent_answers={len(context.get('recent_form_answers', []))}"
        )

    def _select_recent_form_answers(self, normalized_question: str) -> list[str]:
        if not self.run_answer_history:
            return []

        question_terms = {
            term
            for term in normalized_question.split()
            if len(term) > 2 and term not in self.QUESTION_STOPWORDS
        }
        follow_up_markers = [
            "follow up",
            "followup",
            "elaborate",
            "expand",
            "tell us more",
            "tell me more",
            "additionally",
            "also",
            "further",
            "above",
            "previous",
        ]
        is_follow_up = any(marker in normalized_question for marker in follow_up_markers)

        selected: list[str] = []
        for entry in reversed(self.run_answer_history):
            combined_text = self._normalize(f"{entry['question']} {entry['answer']}")
            overlap = len(question_terms & set(combined_text.split()))
            if not is_follow_up and overlap < 2:
                continue
            selected.append(f"Q: {entry['question']} A: {entry['answer']}")
            if len(selected) == 2:
                break

        return list(reversed(selected))

    def _record_run_answer(self, field: dict[str, Any], answer: str) -> None:
        cleaned_answer = (answer or "").strip()
        if not cleaned_answer or len(cleaned_answer) < 24:
            return
        if field.get("tag_name") == "select" or field.get("input_type") in {"checkbox", "radio"}:
            return

        self.run_answer_history.append({"question": field["question"], "answer": cleaned_answer})
        self.run_answer_history = self.run_answer_history[-4:]

    def _is_binary_yes_no_options(self, options: list[dict[str, Any]]) -> bool:
        normalized_options = {
            self._normalize(option.get("label", "") or option.get("value", ""))
            for option in options
            if not option.get("disabled")
        }
        return normalized_options <= self.AFFIRMATIVE_ANSWERS | self.NEGATIVE_ANSWERS and len(normalized_options) >= 2

    def _default_ambiguous_binary_option(
        self,
        field: dict[str, Any],
        options: list[dict[str, Any]],
    ) -> str | None:
        if not self._is_binary_yes_no_options(options):
            return None
        if self._contains_any_term(
            self._field_search_text(field),
            ["agree", "consent", "accept", "privacy", "terms", "certify", "authorize"],
        ):
            return None

        for option in options:
            normalized = self._normalize(option.get("label", "") or option.get("value", ""))
            if normalized in self.NEGATIVE_ANSWERS:
                return option.get("label") or option.get("value")
        return None

    def _should_default_no_for_checkbox(self, field: dict[str, Any]) -> bool:
        normalized_question = self._field_search_text(field)
        if self._contains_any_term(
            normalized_question,
            ["agree", "consent", "accept", "privacy", "terms", "certify", "authorize"],
        ):
            return False
        return True

    def _looks_like_non_answer(self, answer: str) -> bool:
        normalized = self._normalize(answer)
        if not normalized:
            return True
        if any(pattern in normalized for pattern in self.LEAVE_BLANK_PATTERNS):
            return True
        return normalized in {"blank", "na", "n a", "not applicable", "leave blank"}

    def _normalize_answer_for_field(self, field: dict[str, Any], answer: str | None) -> str | None:
        cleaned_answer = self._stringify_scalar_answer(answer)
        cleaned_answer = (cleaned_answer or "").strip()
        if not cleaned_answer:
            return None

        input_type = (field.get("input_type") or "").lower()
        if input_type not in self.TEMPORAL_INPUT_TYPES:
            return cleaned_answer

        if input_type == "datetime-local":
            cleaned_answer = cleaned_answer.replace(" ", "T", 1)

        patterns = {
            "date": r"^\d{4}-\d{2}-\d{2}$",
            "datetime-local": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$",
            "month": r"^\d{4}-\d{2}$",
            "time": r"^\d{2}:\d{2}(:\d{2})?$",
            "week": r"^\d{4}-W\d{2}$",
        }
        return cleaned_answer if re.match(patterns[input_type], cleaned_answer) else None

    def _stringify_scalar_answer(self, answer: Any) -> str | None:
        if answer is None:
            return None
        if isinstance(answer, bool):
            return "Yes" if answer else "No"
        if isinstance(answer, (int, float)):
            return str(answer)
        if isinstance(answer, str):
            return answer
        return str(answer)

    def _can_use_cached_text_answer(self, field: dict[str, Any], answer: str) -> bool:
        if field.get("input_type") in self.TEMPORAL_INPUT_TYPES:
            return self._normalize_answer_for_field(field, answer) is not None
        if field.get("tag_name") == "textarea":
            return True
        cleaned_answer = (answer or "").strip()
        if not cleaned_answer:
            return False
        if len(cleaned_answer) > 120:
            return False
        sentence_markers = cleaned_answer.count(".") + cleaned_answer.count("!") + cleaned_answer.count("?")
        return sentence_markers <= 1 and "\n" not in cleaned_answer

    def _coerce_bool_answer(self, answer: str | None) -> bool | None:
        if isinstance(answer, bool):
            return answer
        normalized = self._normalize(answer or "")
        if not normalized:
            return None
        if normalized in self.AFFIRMATIVE_ANSWERS:
            return True
        if normalized in self.NEGATIVE_ANSWERS:
            return False
        if normalized.startswith("yes ") or normalized.startswith("agree ") or normalized.startswith("true "):
            return True
        if normalized.startswith("no ") or normalized.startswith("false "):
            return False
        return None

    def _focus_element(self, element) -> None:
        try:
            element.click(force=True, timeout=3000)
        except Exception:
            pass

    def _read_text_value(self, element) -> str:
        try:
            return element.input_value(timeout=3000)
        except Exception:
            return element.evaluate("(node) => node.value || ''")

    def _select_has_value(self, element, option: dict[str, Any]) -> bool:
        current_value = element.input_value(timeout=3000)
        if current_value == option.get("value", ""):
            return True
        selected_label = element.evaluate(
            """
            (node) => (node.selectedOptions && node.selectedOptions[0]
                ? (node.selectedOptions[0].textContent || "").trim()
                : "")
            """
        )
        return selected_label == option.get("label", "")

    def _remember_answer(self, question: str, answer: str) -> None:
        if not question or not answer:
            return
        self.memory[question] = answer
        self._save_memory()

    def _forget_cached_answer(self, question: str) -> None:
        if question in self.memory:
            self.memory.pop(question, None)
            self._save_memory()

    def _save_memory(self) -> None:
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory_path.write_text(json.dumps(self.memory, indent=2), encoding="utf-8")
