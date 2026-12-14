from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from app.llm.llm_factory import GeminiProvider
from app.prompt.prompt import PromptManager
from app.services.runnable_history import invoke_agent_with_history
from app.tools.agent_state import AgentState
from app.tools.order_tool import get_order_tools


def langgraph_cancel(prompt: str, session_id: str) -> str:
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

    last_message = invoke_agent_with_history(
        agent,
        prompt,
        session_id,
        PromptManager.get_cancellation_prompt(),
    )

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
