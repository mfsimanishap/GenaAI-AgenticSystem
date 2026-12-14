from langchain.agents import create_agent

from app.llm.llm_factory import GeminiProvider
from app.prompt.prompt import PromptManager
from app.services.runnable_history import invoke_agent_with_history
from app.tools.order_tool import get_order_tools


def langchain_cancel(prompt: str, session_id: str) -> str:
    """Invoke the cancellation agent with the given user prompt."""
    tools = get_order_tools()
    model = GeminiProvider().get_llm()
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=PromptManager.get_cancellation_prompt(),
    )

    last_message = invoke_agent_with_history(agent, prompt, session_id)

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
