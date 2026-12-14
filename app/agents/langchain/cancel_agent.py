from typing import Any, Sequence

from langchain.agents import create_agent
from langchain.agents.middleware.types import InputAgentState
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from app.llm.llm_factory import GeminiProvider
from app.prompt.prompt import PromptManager
from app.tools.order_tool import get_order_tools


def langchain_cancel(prompt: str, history: Sequence[AnyMessage] | None = None) -> str:
    """Invoke the cancellation agent with the given user prompt."""
    tools = get_order_tools()
    model = GeminiProvider().get_llm()
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=PromptManager.get_cancellation_prompt(),
    )

    messages: list[AnyMessage | dict[str, Any]] = list(history or [])
    messages.append(HumanMessage(content=prompt))
    agent_input: InputAgentState = {"messages": messages}
    response = agent.invoke(agent_input)
    messages = response.get("messages", [])

    if not messages:
        raise ValueError("The cancellation agent returned no messages.")
    last_message = messages[-1]

    if not isinstance(last_message, AIMessage):
        raise ValueError("The cancellation agent did not return an AIMessage.")

    content = last_message.content

    if isinstance(content, str) and content.strip():
        return content

    if isinstance(content, list):
        text_content = [
            item["text"]
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and item.get("text")
        ]

        if text_content:
            return "\n".join(text_content)

    raise ValueError("The cancellation agent returned no text response.")
