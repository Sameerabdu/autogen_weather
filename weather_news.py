import asyncio
from ddgs import DDGS
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()


def search_weather_news(city: str) -> str:
    """Search today's current weather news and forecast updates for a specific city."""
    return str(DDGS().news(query=f"{city} weather today", max_results=5))

city = input("Which city? ?")

model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

agent = AssistantAgent(
    name="weather_news",
    model_client=model_client,
    tools=[search_weather_news],
    system_message=(
        "You are a weather news assistant. Always use the search_weather_news tool "
        "to fetch current weather updates for the requested city, then summarize "
        "the findings in exactly 3 short lines."
    ),
    reflect_on_tool_use=True,
)

async def main() -> None:
    await Console(
        agent.run_stream(task=f"Get today's weather news for {city}.")
    )
    await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())