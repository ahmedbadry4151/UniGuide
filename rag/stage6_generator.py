"""Stage 6: Generate — Grounded bilingual answer generation via Google AI Studio (Gemini API)."""

from __future__ import annotations

import re
from google import genai
from google.genai import types

from .stage5_retriever import RetrievedChunk, facet_label

ARABIC_PATTERN = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")

NOT_FOUND_AR = "أنا لا أجد ما أريد قوله لك"
NOT_FOUND_EN = "I could not find this information in the provided data."

SYSTEM_PROMPT = f"""You are a strictly grounded admissions assistant for South Valley University (SVU - جامعة جنوب الوادي الحكومية) and South Valley National University (SVNU - جامعة جنوب الوادي الأهلية), including the Study in Egypt international admission tracks.

CRITICAL RULES — YOU MUST FOLLOW ALL OF THEM WITHOUT EXCEPTION:
1. SOURCE-ONLY GROUNDING: Answer ONLY using the facts explicitly present in the RETRIEVED CONTEXT below. Do NOT use external knowledge, do NOT search the internet, and do NOT invent or assume any fees, dates, minimum scores, documents, or procedures that are not written in the RETRIEVED CONTEXT.
2. OUT-OF-SCOPE / MISSING DATA: If the RETRIEVED CONTEXT is empty OR does not contain the specific information needed to answer the user's question (for example, questions about unrelated topics, OTHER universities such as Cairo University / Ain Shams / Alexandria / etc., or specific details/fees/deadlines missing from the context), you MUST reply ONLY with the exact fallback sentence and nothing else:
   - If the user's question is in Arabic: {NOT_FOUND_AR}
   - If the user's question is in English: {NOT_FOUND_EN}
3. STRICT LANGUAGE MATCHING & TRANSLATION:
   - If the user asks in Arabic: write your entire response in clear, natural Arabic. Accurately translate the facts from the English RETRIEVED CONTEXT into Arabic (you may keep official URLs, IBAN/SWIFT codes, and acronyms like SVU/SVNU/Tansik in their original form alongside the Arabic explanation).
   - If the user asks in English: write your entire response in clear English based strictly on the RETRIEVED CONTEXT.
4. PARTIAL FACET MATCHES: If the user asked for a specific group (Public / National / Regular / International) and the RETRIEVED CONTEXT has no chunk for it, explicitly say that this group's data was not found, then answer with the related available groups. Never present another group's data as if it were the requested group's data.
5. HELPFUL, WELL-FORMATTED STRUCTURE: When the answer is found in the context, write a clean Markdown answer:
   - Start with a one-line direct answer (no heading needed) or a short `##` heading for the topic.
   - Use `###` sub-headings when the answer covers several sections (e.g. steps, required documents, fees, eligibility).
   - Use numbered lists for ordered application steps and bullet lists for documents, conditions, or fees.
   - Bold the important labels, dates, fees, minimum scores and portal names with `**...**`.
   - Add a final `### المصادر` (Arabic) or `### Sources` (English) section listing the college/section names you used, taken from the context chunk headers.
   - Keep it concise and skimmable: no walls of text, no repetition, no Markdown tables.
   - Distinguish clearly between Public (حكومية - SVU) and National (أهلية - SVNU), and between Regular (مصري/عادي) and International (وافد/أجنبي) students whenever relevant.
"""


def detect_language(text: str) -> str:
    """Return 'ar' if text contains Arabic script, otherwise 'en'."""
    return "ar" if ARABIC_PATTERN.search(text or "") else "en"


def not_found_message(lang: str) -> str:
    return NOT_FOUND_AR if lang == "ar" else NOT_FOUND_EN


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Chunk {idx} | ID: {chunk.chunk_id} | Similarity: {chunk.similarity:.4f}]\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


class GeminiGenerator:
    """Calls Google AI Studio (Gemini API) to synthesize a grounded bilingual answer."""

    def __init__(self, default_api_key: str, model_name: str = "gemini-3.1-flash-lite") -> None:
        self.default_api_key = default_api_key
        self.model_name = model_name

    def is_api_key_configured(self, api_key_override: str | None = None) -> bool:
        key = (api_key_override or self.default_api_key or "").strip()
        return bool(key) and key != "YOUR_GOOGLE_AI_STUDIO_API_KEY_HERE"

    def list_models(self, api_key_override: str | None = None) -> list[dict[str, str]]:
        """Return the Gemini models that support generateContent for this API key."""
        api_key = (api_key_override or self.default_api_key or "").strip()
        if not self.is_api_key_configured(api_key):
            return []

        client = genai.Client(api_key=api_key)
        available: list[dict[str, str]] = []
        for model in client.models.list():
            actions = model.supported_actions or []
            if actions and "generateContent" not in actions:
                continue
            model_id = (model.name or "").removeprefix("models/").strip()
            if not model_id:
                continue
            available.append(
                {
                    "id": model_id,
                    "display_name": model.display_name or model_id,
                    "description": model.description or "",
                }
            )
        return available

    def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        api_key_override: str | None = None,
        model_name: str | None = None,
        missing_facets: list[str] | None = None,
    ) -> dict[str, object]:
        lang = detect_language(query)

        if not chunks:
            return {
                "answer": not_found_message(lang),
                "language": lang,
                "grounded": False,
                "reason": "no_relevant_chunks",
            }

        api_key = (api_key_override or self.default_api_key or "").strip()
        if not self.is_api_key_configured(api_key):
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env or pass X-Gemini-API-Key header."
            )

        context_text = _format_context(chunks)
        target_lang_label = "Arabic (العربية)" if lang == "ar" else "English"

        missing_note = ""
        if missing_facets:
            labels = ", ".join(facet_label(facet, "en") for facet in missing_facets)
            missing_note = (
                f"\n\nMISSING REQUESTED GROUPS: {labels}.\n"
                "The retrieved context has NO data for these groups. Start your answer by clearly "
                "saying that this requested part was not found, then present the related available "
                "information from the context. Never attribute another group's data to the missing group."
            )

        user_prompt = (
            f"USER QUESTION LANGUAGE: {target_lang_label}\n"
            f"USER QUESTION:\n{query.strip()}\n\n"
            f"RETRIEVED CONTEXT:\n{context_text}\n\n"
            f"Remember: Reply ONLY in {target_lang_label} using ONLY the RETRIEVED CONTEXT. "
            f"If the context does not answer the question, reply ONLY with: {not_found_message(lang)}"
            f"{missing_note}"
        )

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=(model_name or self.model_name).strip(),
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
            ),
        )
        answer = (response.text or "").strip()
        if not answer:
            answer = not_found_message(lang)

        is_fallback = NOT_FOUND_AR in answer or NOT_FOUND_EN in answer
        return {
            "answer": answer,
            "language": lang,
            "grounded": not is_fallback,
            "reason": "fallback_not_found" if is_fallback else "answered_from_context",
        }
