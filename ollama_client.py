import logging
import re
from typing import Any

import requests
from requests import RequestException


class OllamaClient:
    DEFAULT_MODEL = "llama3"
    LONG_FORM_TERMS = (
        "cover letter",
        "why",
        "describe",
        "tell us",
        "tell me",
        "experience",
        "strength",
        "challenge",
        "project",
        "motivation",
        "interest",
        "background",
    )

    def __init__(self, model: str | None = None, base_url: str = "http://localhost:11434"):
        self.model = (model or self.DEFAULT_MODEL).strip()
        self.base_url = base_url.rstrip("/")
        self.logger = logging.getLogger(__name__)

    def list_models(self) -> list[str]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=30)
            response.raise_for_status()
        except RequestException as exc:
            raise RuntimeError(
                f"Could not connect to Ollama at {self.base_url}. Make sure Ollama is running."
            ) from exc

        data: dict[str, Any] = response.json()
        return [
            model.get("name", "").strip()
            for model in data.get("models", [])
            if model.get("name")
        ]

    def ensure_model_available(self) -> str:
        installed_models = self.list_models()
        if not installed_models:
            raise RuntimeError(
                "No local Ollama models were found. Pull one with `ollama pull <model>` first."
            )

        resolved_model = self._resolve_model_name(installed_models)
        if not resolved_model:
            available = ", ".join(installed_models)
            raise RuntimeError(
                f"Model '{self.model}' is not installed in Ollama. Available models: {available}"
            )

        self.model = resolved_model
        return resolved_model

    def _resolve_model_name(self, installed_models: list[str]) -> str | None:
        requested_model = self.model.strip()
        if requested_model in installed_models:
            return requested_model

        requested_base = requested_model.split(":", 1)[0]
        for installed_model in installed_models:
            if installed_model.split(":", 1)[0] == requested_base:
                return installed_model

        return None

    def generate_answer(self, question: str, context: dict[str, Any]) -> str:
        self.logger.info("Generating answer for question: %s", question)
        prompt = self._build_prompt(question, context)
        answer = self._request_answer(prompt, temperature=0.15)

        if self._should_retry(answer, context):
            self.logger.info("Retrying answer generation.")
            retry_prompt = self._build_prompt(question, context, retry=True)
            answer = self._request_answer(retry_prompt, temperature=0.05)

        answer = self._clean_generated_answer(answer)
        if self._is_blank_response(answer):
            answer = ""
        elif len(answer) > 500:
            answer = self._truncate_answer(answer, 500)

        printable_answer = answer or "[blank]"
        print(f"\nQ: {question}\nA: {printable_answer}\n")
        return answer

    def choose_option(
        self,
        question: str,
        options: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> str | None:
        prompt = self._build_option_prompt(question, options, context)
        answer = self._request_answer(prompt, temperature=0.0)
        matched = self._match_option(answer, options)

        if matched:
            self.logger.info("Chose option: %s", matched)
            print(f"\nQ: {question}\nChosen option: {matched}\n")
            return matched

        cleaned_answer = self._clean_model_output(answer)
        if cleaned_answer.upper() == "BLANK":
            self.logger.info("Model returned BLANK, no option chosen.")
            print(f"\nQ: {question}\nChosen option: BLANK\n")
            return None

        self.logger.warning("Could not match model output to an option: %s", answer)
        print(f"\nQ: {question}\nChosen option could not be matched: {answer}\n")
        return None

    def _build_prompt(self, question: str, context: dict[str, Any], retry: bool = False) -> str:
        is_long_form = self._is_long_form_question(question)
        instructions = [
            "You are filling a job application as the candidate.",
            "Answer using only the supplied context.",
            "Write in first person so the answer sounds like the candidate wrote it.",
            "Keep the tone professional, natural, specific, and human. Do not sound generic, robotic, or overly formal.",
            "Lead with concrete experience or motivation from the context instead of generic enthusiasm.",
            "Use only the strongest evidence that directly answers the question.",
            "If multiple relevant points apply, combine the best 2-3 into one cohesive answer instead of listing everything.",
            "Prefer recent experience only when it is genuinely relevant.",
            "Use recent form answers only when the current question is clearly a follow-up; otherwise ignore them.",
            "Do not invent facts, companies, project names, dates, metrics, or responsibilities.",
            "Do not mention that you were given context, instructions, or candidate notes.",
            "Avoid stock phrases like 'I am excited about the opportunity', 'unique blend', 'meaningful impact', or 'drive innovation' unless the context explicitly supports them.",
            "For short factual fields, return only the requested value with no extra commentary.",
            "If the field is not candidate-related or should be left empty, return BLANK.",
            (
                "For longer written questions, answer in 2-4 crisp sentences with no bullet points."
                if is_long_form
                else "For non-factual text fields, answer in 1-2 crisp sentences with no bullet points."
            ),
        ]
        if retry:
            instructions.append(
                "Relevant evidence exists. Try again with sharper specificity and less filler."
            )

        prompt_parts = ["\n".join(instructions)]
        prompt_parts.extend(self._build_context_sections(context))
        prompt_parts.append(f"Question:\n{question}")
        prompt_parts.append("Answer:")
        return "\n\n".join(prompt_parts)

    def _build_option_prompt(
        self,
        question: str,
        options: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> str:
        instructions = [
            "You are choosing one form option as the candidate.",
            "Use only the supplied context and the question.",
            "Return exactly one option label from the list below.",
            "If none of the options fit or the field should stay empty, return BLANK.",
            "Prefer the most specific valid option and do not explain your reasoning.",
        ]

        option_lines = []
        for option in options:
            label = str(option.get("label", "")).strip()
            value = str(option.get("value", "")).strip()
            if not label and not value:
                continue
            if label and value and label != value:
                option_lines.append(f"- {label} (value: {value})")
            else:
                option_lines.append(f"- {label or value}")

        prompt_parts = ["\n".join(instructions)]
        prompt_parts.extend(self._build_context_sections(context))
        prompt_parts.append("Options:\n" + "\n".join(option_lines))
        prompt_parts.append(f"Question:\n{question}")
        prompt_parts.append("Answer with exactly one option label or BLANK:")
        return "\n\n".join(prompt_parts)

    def _build_context_sections(self, context: dict[str, Any]) -> list[str]:
        sections = [
            ("Question Focus", [context.get("question_focus", "")]),
            ("Candidate Summary", [context.get("candidate_summary", "")]),
            ("Relevant Experience", context.get("relevant_experience", [])),
            ("Relevant Projects", context.get("relevant_projects", [])),
            ("Relevant Skills", context.get("relevant_skills", [])),
            ("Relevant Achievements", context.get("relevant_achievements", [])),
            ("Relevant Education", context.get("relevant_education", [])),
            ("Relevant Preferences", context.get("relevant_preferences", [])),
            ("Supporting Facts", context.get("supporting_facts", [])),
            ("Best Matching Highlights", context.get("relevant_highlights", [])),
            ("Relevant Certifications", context.get("relevant_certifications", [])),
            ("Relevant Research And Patents", context.get("relevant_research", [])),
            ("Recent Form Answers", context.get("recent_form_answers", [])),
        ]

        prompt_sections = []
        for title, items in sections:
            lines = [item for item in items if item]
            if not lines:
                continue
            prompt_sections.append(f"{title}:\n" + "\n".join(f"- {line}" for line in lines))
        return prompt_sections

    def _request_answer(self, prompt: str, temperature: float) -> str:
        self.logger.info("Sending prompt to Ollama model and awaiting response.")
        self.logger.debug("Ollama prompt:\n%s", prompt)
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": temperature},
                },
                timeout=120,
            )
            response.raise_for_status()
        except RequestException as exc:
            self.logger.error("Failed to generate answer from Ollama: %s", exc)
            raise RuntimeError(
                f"Failed to generate an answer with Ollama model '{self.model}'."
            ) from exc

        data = response.json()
        answer = data.get("response", "").strip()

        self.logger.info("Received answer from Ollama model.")
        self.logger.debug("Ollama raw response:\n%s", answer)

        if not answer:
            self.logger.warning("Ollama returned an empty response.")
            raise RuntimeError("Ollama returned an empty response.")
        return answer

    def _should_retry(self, answer: str, context: dict[str, Any]) -> bool:
        lowered_answer = answer.lower()
        if "not applicable" in lowered_answer or lowered_answer.strip() in {"n/a", "na"}:
            return True

        has_relevant_background = any(
            context.get(key)
            for key in ["relevant_experience", "relevant_projects", "relevant_skills"]
        )
        if not has_relevant_background:
            return False

        bad_phrases = [
            "no experience",
            "no direct experience",
            "do not have experience",
            "don't have experience",
            "have not worked on",
        ]
        return any(phrase in lowered_answer for phrase in bad_phrases)

    def _match_option(self, answer: str, options: list[dict[str, Any]]) -> str | None:
        cleaned_answer = self._clean_model_output(answer)
        normalized_answer = self._normalize(cleaned_answer)
        if not normalized_answer:
            return None

        for option in options:
            label = str(option.get("label", "")).strip()
            value = str(option.get("value", "")).strip()
            if self._normalize(label) == normalized_answer or self._normalize(value) == normalized_answer:
                return label or value

        return None

    def _clean_model_output(self, answer: str) -> str:
        cleaned = (answer or "").strip()
        cleaned = cleaned.splitlines()[0].strip()
        cleaned = cleaned.strip('"\'` ')
        return cleaned

    def _clean_generated_answer(self, answer: str) -> str:
        cleaned = (answer or "").strip()
        cleaned = re.sub(r"^\s*answer\s*:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^\s*response\s*:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.strip('"\'` ')

        if "\n" not in cleaned:
            return cleaned

        lines = []
        for raw_line in cleaned.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            line = re.sub(r"^[-*]\s+", "", line)
            lines.append(line)
        return " ".join(lines).strip()

    def _is_blank_response(self, answer: str) -> bool:
        normalized = self._normalize(answer)
        if not normalized:
            return True
        blank_markers = ["blank", "n a", "na", "not applicable", "leave blank"]
        return any(
            normalized == marker
            or normalized.startswith(f"{marker} ")
            or f" {marker} " in f" {normalized} "
            for marker in blank_markers
        )

    def _normalize(self, text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()

    def _is_long_form_question(self, question: str) -> bool:
        normalized_question = self._normalize(question)
        return any(term in normalized_question for term in self.LONG_FORM_TERMS)

    def _truncate_answer(self, answer: str, limit: int) -> str:
        trimmed = (answer or "").strip()
        if len(trimmed) <= limit:
            return trimmed

        snippet = trimmed[:limit].rstrip()
        last_sentence_break = max(
            snippet.rfind(". "),
            snippet.rfind("! "),
            snippet.rfind("? "),
            snippet.rfind("."),
            snippet.rfind("!"),
            snippet.rfind("?"),
        )
        if last_sentence_break >= 40:
            return snippet[: last_sentence_break + 1].strip()

        last_space = snippet.rfind(" ")
        if last_space >= 40:
            return snippet[:last_space].strip()

        return snippet
