"""Runnable history configuration for agent conversations."""

from typing import Any

from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

from app.config.config import settings
from app.runtime_context import CustomerContext
from app.services.conversation_history import AGENT_CHAT_HISTORY_KEY_PREFIX


def get_session_history(session_id: str) -> RedisChatMessageHistory:
    """Return Redis-backed messages for a conversation session."""

    return RedisChatMessageHistory(
        session_id=session_id,
        url=settings.REDIS_URL,
        key_prefix=AGENT_CHAT_HISTORY_KEY_PREFIX,
    )


def invoke_agent_with_history(
    agent: Runnable[Any, Any],
    prompt: str,
    session_id: str,
    system_prompt: str | None = None,
) -> AIMessage:
    """Invoke an agent with Redis-backed history keyed by session ID."""

    def invoke(inputs: dict[str, list[BaseMessage]]) -> AIMessage:
        messages = inputs["messages"]
        agent_messages = (
            [SystemMessage(content=system_prompt), *messages]
            if system_prompt is not None
            else messages
        )
        response = agent.invoke({"messages": agent_messages})
        response_messages = response.get("messages", [])

        if not response_messages:
            raise ValueError("The agent returned no messages.")

        last_message = response_messages[-1]
        if not isinstance(last_message, AIMessage):
            raise ValueError("The agent did not return an AIMessage.")

        return last_message

    agent_with_history = RunnableWithMessageHistory(
        RunnableLambda(invoke),
        get_session_history,
        input_messages_key="messages",
    )

    result = agent_with_history.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"configurable": {"session_id": session_id}},
    )

    if not isinstance(result, AIMessage):
        raise ValueError("The agent returned an invalid response.")

    return result


def invoke_workflow_with_history(
    agent: Runnable[Any, Any],
    prompt: str,
    session_id: str,
    system_prompt: str,
    agent_config: RunnableConfig,
    customer_context: CustomerContext,
) -> dict[str, Any]:
    """Invoke an order workflow with session history and preserve its result."""

    workflow_result: dict[str, Any] = {}

    def invoke(inputs: dict[str, list[BaseMessage]]) -> AIMessage:
        messages = inputs["messages"]
        result = agent.invoke(
            {
                "messages": [
                    SystemMessage(content=system_prompt),
                    *messages,
                ]
            },
            config=agent_config,
            context=customer_context,
        )
        workflow_result["result"] = result

        if result.get("__interrupt__"):
            return AIMessage(content="This order operation is pending approval.")

        response_messages = result.get("messages", [])
        for message in reversed(response_messages):
            if isinstance(message, AIMessage) and not message.tool_calls:
                return message

        raise ValueError("The order agent did not return a final AI response.")

    agent_with_history = RunnableWithMessageHistory(
        RunnableLambda(invoke),
        get_session_history,
        input_messages_key="messages",
    )

    agent_with_history.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"configurable": {"session_id": session_id}},
    )

    if "result" not in workflow_result:
        raise ValueError("The order agent returned no result.")

    result = workflow_result["result"]
    if not isinstance(result, dict):
        raise ValueError("The order agent returned an invalid result.")

    return result
