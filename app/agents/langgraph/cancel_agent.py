from typing import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from app.llm.llm_factory import GeminiProvider
from app.prompt.prompt import PromptManager
from app.tools.agent_state import AgentState
from app.tools.order_tool import get_order_tools


def langgraph_cancel(prompt: str, history: Sequence[BaseMessage] | None = None) -> str:
    """Invoke the cancellation agent with the given user prompt."""
    tools = get_order_tools()
    model = GeminiProvider().get_llm().bind_tools(tools)

    def model_call(state: AgentState) -> AgentState:
        """Call the model with the current messages."""
        return {"messages": [model.invoke(state["messages"])]}

    def should_continue(state: AgentState) -> str:
        """Run cancellation tools when the model requests them."""
        messages = state["messages"]

        if messages and isinstance(messages[-1], AIMessage) and messages[-1].tool_calls:
            return "continue"

        return "end"

    graph = StateGraph(AgentState)
    graph.add_node("agent", model_call)
    graph.add_node("tools", ToolNode(tools=tools))
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"continue": "tools", "end": END},
    )
    graph.add_edge("tools", "agent")
    agent = graph.compile()

    messages: list[BaseMessage] = [
        SystemMessage(content=PromptManager.get_cancellation_prompt())
    ]
    if history:
        messages.extend(history)
    messages.append(HumanMessage(content=prompt))

    response = agent.invoke({"messages": messages})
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
