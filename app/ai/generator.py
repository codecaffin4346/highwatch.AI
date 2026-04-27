"""
AI Answer Generator — Gemini-based RAG answer generation.
Produces grounded answers with source citations.
"""

import json
import logging
from typing import Dict, List, Optional

import google.generativeai as genai

from app.config import settings

logger = logging.getLogger(__name__)

# System prompt that enforces grounded, source-cited answers
SYSTEM_PROMPT = """You are a highly accurate and helpful document assistant. Your role is to answer questions using ONLY the provided document context.

STRICT RULES:
1. ONLY use information from the provided context to answer questions
2. If the answer is not found in the context, clearly state: "I don't have enough information in the available documents to answer this question."
3. ALWAYS cite the source document name(s) for every claim you make
4. Be precise and comprehensive — include all relevant details from the context
5. Use direct quotes from documents when appropriate
6. Structure your answers clearly with proper formatting
7. If multiple documents contain relevant information, synthesize them and cite each source

FORMAT YOUR RESPONSE AS JSON:
{
    "answer": "Your detailed answer here with inline source citations",
    "sources": ["filename1.pdf", "filename2.docx"],
    "confidence": "high/medium/low"
}"""

QUERY_TEMPLATE = """
DOCUMENT CONTEXT:
{context}

---

USER QUESTION: {query}

Please answer the question based ONLY on the document context above. Return your response as valid JSON with "answer", "sources", and "confidence" fields.
"""


class AnswerGenerator:
    """Gemini-powered RAG answer generator."""

    def __init__(self):
        self._model = None
        self._configure()

    def _configure(self):
        """Configure the Gemini API."""
        if not settings.GEMINI_API_KEY:
            logger.warning("GEMINI_API_KEY not set — AI generation will fail")
            return
        genai.configure(api_key=settings.GEMINI_API_KEY)

    @property
    def model(self):
        """Lazy-load the generative model."""
        if self._model is None:
            self._model = genai.GenerativeModel(
                model_name=settings.GEMINI_MODEL,
                system_instruction=SYSTEM_PROMPT,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,      # Low for factual accuracy
                    top_p=0.95,
                    max_output_tokens=2048,
                ),
            )
            logger.info(f"Loaded Gemini model: {settings.GEMINI_MODEL}")
        return self._model

    def _build_context(self, chunks: List[Dict]) -> str:
        """Build the context string from retrieved chunks."""
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            file_name = chunk.get("file_name", "Unknown")
            score = chunk.get("score", 0)
            text = chunk.get("text", "")
            context_parts.append(
                f"[Source {i}: {file_name} (relevance: {score:.2f})]\n{text}"
            )
        return "\n\n---\n\n".join(context_parts)

    def generate_answer(
        self,
        query: str,
        chunks: List[Dict],
    ) -> Dict:
        """
        Generate a grounded answer from retrieved document chunks.

        Args:
            query: The user's question.
            chunks: List of relevant chunk dicts from vector search.

        Returns:
            Dict with "answer", "sources", "confidence", and "chunks_used".
        """
        if not chunks:
            return {
                "answer": "I don't have any documents to search through. Please sync your Google Drive first using the /sync-drive endpoint.",
                "sources": [],
                "confidence": 0.0,
                "chunks_used": 0,
            }

        # Build context from chunks
        context = self._build_context(chunks)

        # Build the prompt
        prompt = QUERY_TEMPLATE.format(context=context, query=query)

        try:
            # Generate response
            response = self.model.generate_content(prompt)
            raw_text = response.text.strip()

            # Parse JSON response
            result = self._parse_response(raw_text, chunks)
            result["chunks_used"] = len(chunks)
            return result

        except Exception as e:
            logger.error(f"Generation error: {e}")
            return {
                "answer": f"I encountered an error generating the answer: {str(e)}",
                "sources": [],
                "confidence": 0.0,
                "chunks_used": len(chunks),
            }

    def _parse_response(self, raw_text: str, chunks: List[Dict]) -> Dict:
        """Parse the LLM response, handling both JSON and plain text."""

        # Try to extract JSON from the response
        try:
            # Strip markdown code blocks if present
            text = raw_text
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

            parsed = json.loads(text)

            # Map confidence string to float
            confidence_map = {"high": 0.9, "medium": 0.6, "low": 0.3}
            confidence = parsed.get("confidence", "medium")
            if isinstance(confidence, str):
                confidence = confidence_map.get(confidence.lower(), 0.5)

            return {
                "answer": parsed.get("answer", raw_text),
                "sources": parsed.get("sources", []),
                "confidence": confidence,
            }

        except (json.JSONDecodeError, AttributeError):
            # Fallback: use raw text as answer, extract sources from chunks
            logger.warning("Could not parse JSON from LLM response, using raw text")
            unique_sources = list(set(c.get("file_name", "") for c in chunks))
            return {
                "answer": raw_text,
                "sources": unique_sources,
                "confidence": 0.5,
            }
