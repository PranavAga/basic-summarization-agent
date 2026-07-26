import json
import asyncio
from typing import Any
from urllib.parse import urlparse

import requests
from pydantic import BaseModel
from bs4 import BeautifulSoup
from openai import AsyncOpenAI


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class KeyPointExtractionRequest(BaseModel):
    """Request model for key point extraction"""

    text: str | None = None
    url: str | None = None
    max_points: int = 5


class LengthAdjustmentRequest(BaseModel):
    """Request model for length-constrained summarization"""

    text: str | None = None
    url: str | None = None
    target_words: int | None = None
    target_format: str | None = None  # e.g. "1-page executive brief", "3 sentences"


class SentimentToneRequest(BaseModel):
    """Request model for sentiment & tone profiling"""

    texts: list[str] | None = None
    url: str | None = None


# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


class KeyPointResult(BaseModel):
    """Key point extraction result information"""

    key_points: list[str]
    source_word_count: int


class LengthAdjustedResult(BaseModel):
    """Length-adjusted summary result information"""

    summary: str
    word_count: int
    target: str


class SentimentToneResult(BaseModel):
    """Sentiment & tone profiling result information"""

    overall_sentiment: str
    tone: str
    pain_points: list[str]
    summary: str
    items_analyzed: int


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class SummarizerResponse(BaseModel):
    """Base response model for summarization operations"""

    status: str
    message: str
    error_message: str | None = None


class KeyPointExtractionResponse(SummarizerResponse):
    """Response model for key point extraction"""

    data: KeyPointResult | None = None


class LengthAdjustmentResponse(SummarizerResponse):
    """Response model for length adjustment"""

    data: LengthAdjustedResult | None = None


class SentimentToneResponse(SummarizerResponse):
    """Response model for sentiment & tone profiling"""

    data: SentimentToneResult | None = None


class SummarizerToolset:
    """Summarization toolset for extracting key points, adjusting length,
    and profiling sentiment/tone across text and web content"""

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        model: str = "gpt-4o-mini",
    ):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            }
        )
        # Summarization has no free algorithmic equivalent to Google Translate,
        # so each tool performs its own LLM call to do the actual work.
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def _extract_text_from_url(self, url: str) -> tuple[str, str | None]:
        """Extract text content from a URL

        Args:
            url: The URL to extract text from

        Returns:
            Tuple of (extracted_text, page_title)
        """
        try:
            parsed = urlparse(url)
            if not parsed.scheme or not parsed.netloc:
                raise ValueError("Invalid URL format")

            response = self.session.get(url, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, "html.parser")

            for script in soup(["script", "style"]):
                script.decompose()

            title = soup.find("title")
            page_title = title.get_text().strip() if title else None

            body = soup.find("body")
            text = body.get_text() if body else soup.get_text()

            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = " ".join(chunk for chunk in chunks if chunk)

            return text, page_title

        except Exception as e:
            raise Exception(f"Failed to extract text from URL: {str(e)}")

    @staticmethod
    def _word_count(text: str) -> int:
        return len(text.split())

    async def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Make a single, focused chat completion call and return raw text content"""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=1500,
        )
        return (response.choices[0].message.content or "").strip()

    @staticmethod
    def _parse_json_content(raw: str) -> dict:
        """Parse a JSON object out of an LLM response, stripping code fences if present"""
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
        return json.loads(cleaned.strip())

    # -----------------------------------------------------------------
    # Tools
    # -----------------------------------------------------------------

    async def extract_key_points(
        self,
        text: str | None = None,
        url: str | None = None,
        max_points: int = 5,
    ) -> str:
        """Extract a bulleted list of core facts, main takeaways, or action items from text or a URL

        Args:
            text: Text to extract key points from (optional if url is provided)
            url: URL to extract content from and pull key points out of (optional if text is provided)
            max_points: Maximum number of key points to return (default: 5)

        Returns:
            str: JSON-encoded key points and source word count
        """
        try:
            if text and url:
                return json.dumps({"status": "error", "error_message": "Provide either text or url, not both"})
            if not text and not url:
                return json.dumps({"status": "error", "error_message": "Provide either text or url"})

            if url:
                text, _ = self._extract_text_from_url(url)

            if not text.strip():
                return json.dumps({"status": "error", "error_message": "No text content available"})

            source_word_count = self._word_count(text)
            content = text[:8000]

            system_prompt = (
                "You extract key points from text. Respond ONLY with a JSON object of the form "
                '{"key_points": ["...", "..."]}. Each key point should be a single concise sentence '
                f"capturing a core fact, main takeaway, or action item. Return at most {max_points} points, "
                "ordered by importance. No preamble, no markdown fences."
            )
            raw = await self._call_llm(system_prompt, content)
            parsed = self._parse_json_content(raw)
            key_points = parsed.get("key_points", [])[:max_points]

            result = KeyPointResult(key_points=key_points, source_word_count=source_word_count)
            return KeyPointExtractionResponse(
                status="success", message="Key points extracted", data=result
            ).model_dump_json()

        except Exception as e:
            return json.dumps({"status": "error", "error_message": f"Key point extraction failed: {str(e)}"})

    async def adjust_length(
        self,
        text: str | None = None,
        url: str | None = None,
        target_words: int | None = None,
        target_format: str | None = None,
    ) -> str:
        """Re-summarize text or URL content to meet a strict length constraint

        Args:
            text: Text to summarize (optional if url is provided)
            url: URL to extract content from and summarize (optional if text is provided)
            target_words: Target word count for the summary (e.g. 50)
            target_format: Named target format instead of a word count (e.g. "1-page executive brief", "3 sentences")

        Returns:
            str: JSON-encoded summary constrained to the target length
        """
        try:
            if text and url:
                return json.dumps({"status": "error", "error_message": "Provide either text or url, not both"})
            if not text and not url:
                return json.dumps({"status": "error", "error_message": "Provide either text or url"})
            if not target_words and not target_format:
                return json.dumps(
                    {"status": "error", "error_message": "Provide either target_words or target_format"}
                )

            if url:
                text, _ = self._extract_text_from_url(url)

            if not text.strip():
                return json.dumps({"status": "error", "error_message": "No text content available"})

            content = text[:12000]
            target_desc = (
                f"exactly {target_words} words or fewer" if target_words else target_format
            )

            system_prompt = (
                "You are a precise summarizer. Summarize the user's content to fit the stated length "
                f"constraint: {target_desc}. Preserve the most important facts and meaning. "
                "Respond ONLY with a JSON object of the form {\"summary\": \"...\"}. No preamble, no markdown fences."
            )
            raw = await self._call_llm(system_prompt, content)
            parsed = self._parse_json_content(raw)
            summary = parsed.get("summary", "")

            result = LengthAdjustedResult(
                summary=summary,
                word_count=self._word_count(summary),
                target=target_desc,
            )
            return LengthAdjustmentResponse(
                status="success", message="Summary generated", data=result
            ).model_dump_json()

        except Exception as e:
            return json.dumps({"status": "error", "error_message": f"Length adjustment failed: {str(e)}"})

    async def profile_sentiment_tone(
        self,
        texts: list[str] | None = None,
        url: str | None = None,
    ) -> str:
        """Summarize overall sentiment, tone, and recurring pain points across a batch of reviews, tickets, or emails

        Args:
            texts: List of text items to analyze, such as reviews, support tickets, or emails (optional if url is provided)
            url: URL to extract a single block of feedback content from (optional if texts is provided)

        Returns:
            str: JSON-encoded sentiment/tone profile with a narrative summary and pain points
        """
        try:
            if texts and url:
                return json.dumps({"status": "error", "error_message": "Provide either texts or url, not both"})
            if not texts and not url:
                return json.dumps({"status": "error", "error_message": "Provide either texts or url"})

            if url:
                extracted, _ = self._extract_text_from_url(url)
                texts = [extracted]

            texts = [t for t in texts if t and t.strip()]
            if not texts:
                return json.dumps({"status": "error", "error_message": "No text content available"})

            numbered = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(texts))[:12000]

            system_prompt = (
                "You analyze a batch of customer feedback items (reviews, support tickets, or emails). "
                'Respond ONLY with a JSON object of the form {"overall_sentiment": "positive|negative|mixed|neutral", '
                '"tone": "...", "pain_points": ["...", "..."], "summary": "..."}. '
                "overall_sentiment is a single label. tone is a short phrase describing the emotional register "
                "(e.g. frustrated, appreciative, urgent). pain_points is a list of recurring, concrete complaints. "
                "summary is a short paragraph synthesizing the above. No preamble, no markdown fences."
            )
            raw = await self._call_llm(system_prompt, numbered)
            parsed = self._parse_json_content(raw)

            result = SentimentToneResult(
                overall_sentiment=parsed.get("overall_sentiment", "unknown"),
                tone=parsed.get("tone", "unknown"),
                pain_points=parsed.get("pain_points", []),
                summary=parsed.get("summary", ""),
                items_analyzed=len(texts),
            )
            return SentimentToneResponse(
                status="success", message="Sentiment & tone profile generated", data=result
            ).model_dump_json()

        except Exception as e:
            return json.dumps({"status": "error", "error_message": f"Sentiment/tone profiling failed: {str(e)}"})

    def get_tools(self) -> dict[str, Any]:
        """Return dictionary of available tools for OpenAI function calling"""
        return {
            "extract_key_points": self,
            "adjust_length": self,
            "profile_sentiment_tone": self,
        }