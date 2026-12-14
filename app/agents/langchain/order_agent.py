from functools import lru_cache

from langchain_protocol import Command

from app.database.checkpointer import get_checkpointer
from app.llm.llm_factory import GeminiProvider
from app.prompt.prompt import PromptManager
from app.runtime_context import CustomerContext
from app.services.agent_context_service import AgentContextService
from app.tools.order_tool import get_order_tools
from langchain.agents import create_agent
from typing import Any
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.types import Command

from app.services.runnable_history import invoke_workflow_with_history


@lru_cache(maxsize=1)
def get_langchain_order_agent():
    """Create and cache the langchain order agent"""
    tools = get_order_tools()
    model = GeminiProvider().get_llm()

    return create_agent(
        model=model,
        tools=tools,
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "create_order": {
                        "allowed_decisions": ["approve", "reject"],
                    },
                    "deduct_inventory": {
                        "allowed_decisions": ["approve", "reject"],
                    },
                    "get_product": False,
                },
                description_prefix="Order operation pending human approval",
            ),
        ],
        checkpointer=get_checkpointer(),
        context_schema=CustomerContext,
    )


def start_langchain_order(
    prompt: str,
    thread_id: str,
    session_id: str,
    customer_context: CustomerContext | None = None,
) -> dict[str, Any]:
    """Start a new LangChain order workflow."""

    if customer_context is None:
        raise ValueError("Customer context is required.")

    context = AgentContextService().get_order_context()

    agent = get_langchain_order_agent()
    return invoke_workflow_with_history(
        agent=agent,
        prompt=prompt,
        session_id=session_id,
        system_prompt=PromptManager.get_order_prompt(context),
        agent_config={
            "configurable": {
                "thread_id": thread_id,
            }
        },
        customer_context=customer_context,
    )


def resume_langchain_order(
    thread_id: str,
    decisions: list[dict[str, Any]],
    customer_context: CustomerContext | None = None,
) -> dict[str, Any]:
    """Resume a paused LangChain order workflow."""

    if customer_context is None:
        raise ValueError("Customer context is required.")

    agent = get_langchain_order_agent()

    return agent.invoke(
        Command(
            resume={
                "decisions": decisions,
            }
        ),
        config={
            "configurable": {
                "thread_id": thread_id,
            }
        },
        context=customer_context,
    )
