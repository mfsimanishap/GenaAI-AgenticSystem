from typing import Any, Sequence

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from app.llm.llm_factory import GeminiProvider
from app.prompt.prompt import PromptManager
from app.tools.enquiry_tool import get_enquiry_tools


def langchain_enquiry(
    prompt: str,
    history: Sequence[AnyMessage] | None = None,
) -> str:
    agent = create_agent(
        model=GeminiProvider().get_llm(),
        tools=get_enquiry_tools(),
        system_prompt=PromptManager.get_enquiry_prompt(),
    )

    messages: list[AnyMessage | dict[str, Any]] = list(history or [])
    messages.append(HumanMessage(content=prompt))
    response = agent.invoke({"messages": messages})

    messages = response.get("messages", [])
    if not messages:
        raise ValueError("The enquiry agent returned no messages.")

    last_message = messages[-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError("The enquiry agent did not return an AIMessage.")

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

    raise ValueError("The enquiry agent returned no text response.")
