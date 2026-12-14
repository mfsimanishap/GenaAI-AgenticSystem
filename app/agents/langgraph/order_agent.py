from functools import lru_cache

from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, Command

from app.database.checkpointer import get_checkpointer
from app.llm.llm_factory import GeminiProvider
from app.prompt.prompt import PromptManager
from app.runtime_context import CustomerContext
from app.services.agent_context_service import AgentContextService
from app.tools.agent_state import AgentState
from app.tools.order_tool import get_order_tools
from langchain_core.messages import AIMessage, ToolMessage

from app.services.runnable_history import invoke_workflow_with_history


def _route_after_approval(state: AgentState) -> str:
    """Choose whether to execute approved tools, continue, or finish."""

    last_message = state["messages"][-1]

    if isinstance(last_message, ToolMessage):
        return "agent"

    if isinstance(last_message, AIMessage) and not last_message.tool_calls:
        return "end"

    return "tools"


@lru_cache(maxsize=1)
def get_order_graph():
    tools = get_order_tools()
    model = GeminiProvider().get_llm().bind_tools(tools)
    tool_node = ToolNode(tools=tools)

    def model_call(state: AgentState) -> AgentState:
        """Call the model with the current messages."""
        return {"messages": [model.invoke(state["messages"])]}

    def should_continue(state: AgentState) -> str:
        """Check whether the model has requested tool execution."""
        messages = state["messages"]

        if not messages:
            return "end"

        last_message = messages[-1]

        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            if all(
                tool_call["name"] == "check_product_exists"
                for tool_call in last_message.tool_calls
            ):
                return "lookup"
            return "continue"

        return "end"

    def human_approval(state: AgentState) -> dict:
        """Pause execution until a human approves or rejects tool calls."""

        last_message = state["messages"][-1]

        if not isinstance(last_message, AIMessage):
            raise ValueError("Expected an AIMessage containing tool calls.")

        if not last_message.tool_calls:
            raise ValueError("No tool calls found for approval.")

        approval_request = {
            "message": (
                "Please review the details below. The requested order action "
                "will only be performed if you approve."
            ),
            "tool_calls": [
                {
                    "name": tool_call["name"],
                    "arguments": tool_call["args"],
                    "id": tool_call["id"],
                }
                for tool_call in last_message.tool_calls
            ],
        }

        approved = interrupt(approval_request)

        if approved is True:
            return {}

        rejection_messages = [
            ToolMessage(
                content="The human reviewer rejected this operation. "
                "Do not execute it.",
                tool_call_id=tool_call["id"],
            )
            for tool_call in last_message.tool_calls
        ]

        return {
            "messages": [
                *rejection_messages,
                AIMessage(
                    content="Your order was not placed because you rejected "
                    "the approval."
                ),
            ]
        }

    graph = StateGraph(AgentState, context_schema=CustomerContext)
    graph.add_node("agent", model_call)
    graph.add_node("human_approval", human_approval)
    graph.add_node("tools", ToolNode(tools=tools))

    graph.set_entry_point("agent")

    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"continue": "human_approval", "lookup": "tools", "end": END},
    )

    graph.add_conditional_edges(
        "human_approval",
        _route_after_approval,
        {"tools": "tools", "agent": "agent", "end": END},
    )

    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=get_checkpointer())


def start_order_agent(
    prompt: str,
    thread_id: str,
    session_id: str,
    customer_context: CustomerContext | None = None,
):
    """Start a new order workflow."""

    if customer_context is None:
        raise ValueError("Customer context is required.")

    context = AgentContextService().get_order_context()

    agent = get_order_graph()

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


def resume_order_agent(
    thread_id: str,
    approved: bool,
    customer_context: CustomerContext | None = None,
):
    """Resume a paused order workflow after human approval."""

    if customer_context is None:
        raise ValueError("Customer context is required.")

    agent = get_order_graph()

    return agent.invoke(
        Command(resume=approved),
        config={
            "configurable": {
                "thread_id": thread_id,
            }
        },
        context=customer_context,
    )
