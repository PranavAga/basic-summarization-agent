import logging
import os

import click
import uvicorn

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
)
from dotenv import load_dotenv
from openai_agent_executor import (
    OpenAIAgentExecutor,  # type: ignore[import-untyped]
)
from summarizer_toolset import SummarizerToolset  # type: ignore[import-untyped]
from starlette.applications import Starlette

load_dotenv()

logging.basicConfig()

SYSTEM_PROMPT = (
    "You are the Summarization Agent, an assistant that summarizes text and web content. "
    "You have three tools available:\n"
    "- extract_key_points: pull out a bulleted list of core facts, main takeaways, or action items\n"
    "- adjust_length: re-summarize content to meet a strict length constraint (a word count or a "
    "named format like a 1-page executive brief)\n"
    "- profile_sentiment_tone: summarize overall sentiment, tone, and recurring pain points across "
    "a batch of reviews, support tickets, or emails\n\n"
    "Always call the tool that matches what the user is asking for. If the user gives a URL, pass "
    "it as the url argument rather than fetching or restating its contents yourself. If the user's "
    "request is ambiguous between skills, prefer extract_key_points as the default. After a tool "
    "returns its JSON result, present the answer to the user in clear, readable prose or a bulleted "
    "list as appropriate -- do not show raw JSON."
)


@click.command()
@click.option("--host", "host", default="localhost")
@click.option("--port", "port", default=5001)
def main(host: str, port: int):
    base_url = None
    model = "gpt-4o-mini"

    if os.getenv("OPENAI_API_KEY"):
        api_key = os.getenv("OPENAI_API_KEY")
    elif os.getenv("OPENROUTER_API_KEY"):
        api_key = os.getenv("OPENROUTER_API_KEY")
        base_url = "https://openrouter.ai/api/v1"
        model = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")
    elif os.getenv("MINIMAX_API_KEY"):
        api_key = os.getenv("MINIMAX_API_KEY")
        base_url = os.getenv("MINIMAX_BASE_URL", "https://api.minimax.io/v1")
        model = os.getenv("MINIMAX_MODEL", "MiniMax-M2.7")
    else:
        api_key = None

    if not api_key:
        raise ValueError(
            "One of OPENAI_API_KEY, OPENROUTER_API_KEY, or MINIMAX_API_KEY must be set"
        )

    key_point_skill = AgentSkill(
        id="extract-key-points",
        name="Key Point Extraction",
        description="Pull out a bulleted list of core facts, main takeaways, or action items from a short block of text.",
        tags=["summarization", "key-points", "extraction", "bullets", "action-items"],
        examples=[
            "Extract the key points from this article as bullets",
            "What are the main takeaways from this text?",
            "Pull the action items out of this meeting transcript",
        ],
    )

    length_skill = AgentSkill(
        id="adjust-length",
        name="Length Adjustment",
        description="Re-summarize existing content to meet strict length constraints.",
        tags=["summarization", "length", "compression", "executive-brief", "word-count"],
        examples=[
            "Summarize this in 50 words",
            "Make this a 1-page executive brief",
            "Condense this report to 3 sentences",
        ],
    )

    sentiment_skill = AgentSkill(
        id="sentiment-tone-profiling",
        name="Sentiment & Tone Profiling",
        description="Summarize non-verbal context, overall sentiment, and tone across customer feedback, support tickets, or emails.",
        tags=["summarization", "sentiment", "tone", "customer-feedback", "reviews", "support-tickets"],
        examples=[
            "Summarize customer pain points and overall sentiment across these 20 reviews",
            "What's the overall tone of this support ticket thread?",
            "Profile the sentiment in this batch of customer emails",
        ],
    )

    # AgentCard for OpenAI-based agent
    agent_card = AgentCard(
        name="Summarization Agent",
        description="An agent that extracts key points, adjusts summary length, and profiles sentiment/tone across text and web content",
        url=f"http://{host}:{port}/",
        version="1.0.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=True),
        skills=[key_point_skill, length_skill, sentiment_skill],
    )

    toolset = SummarizerToolset(api_key=api_key, base_url=base_url, model=model)

    agent_executor = OpenAIAgentExecutor(
        card=agent_card,
        tools=toolset.get_tools(),
        api_key=api_key,
        system_prompt=SYSTEM_PROMPT,
        base_url=base_url,
        model=model,
    )

    request_handler = DefaultRequestHandler(
        agent_executor=agent_executor, task_store=InMemoryTaskStore()
    )

    a2a_app = A2AStarletteApplication(
        agent_card=agent_card, http_handler=request_handler
    )
    routes = a2a_app.routes()

    app = Starlette(routes=routes)

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()