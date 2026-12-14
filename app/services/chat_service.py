
"""Orchestrate chat routing, agent execution, and conversation history."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, AnyMessage

from app.agents.langchain.cancel_agent import langchain_cancel
from app.agents.langchain.enquiry_agent import langchain_enquiry
from app.agents.langchain.order_agent import (
    resume_langchain_order,
    start_langchain_order,
)

from app.agents.langgraph.cancel_agent import langgraph_cancel
from app.agents.langgraph.enquiry_agent import langgraph_enquiry
from app.agents.langgraph.order_agent import (
    resume_order_agent,
    start_order_agent,
)

from app.constants.constants import AgentFramework, AgentName
from app.runtime_context import CustomerContext
from app.services.agent_context_service import AgentContextService
from app.services.agent_router import AgentRouter
from app.services.conversation_history import ConversationHistoryService


@dataclass(frozen=True)
class ChatResult:
    """Represent the result of an agent execution."""

    response: str | None
    selected_agent: AgentName
    requires_approval: bool = False
    approval_request: dict[str, Any] | None = None
    thread_id: str | None = None


class ChatService:
    """Orchestrate agent execution and conversation history."""

    def __init__(
        self,
        history_service: ConversationHistoryService,
    ) -> None:
        """Initialize the chat service.

        Args:
            history_service: Service used to read and persist conversation state.
        """
        self.history_service = history_service
        self.agent_router = AgentRouter()

    def process(
        self,
        session_id: UUID,
        message: str,
        customer_context: CustomerContext,
        framework: AgentFramework,
    ) -> ChatResult:
        """Route a customer message and execute the selected agent."""

        normalized_session_id = str(session_id)

        previous_agent = self.history_service.get_agent_selection(
            normalized_session_id
        )

        selected_agent = self.agent_router.route(
            message,
            previous_agent,
        )

        agent_history = self.history_service.get_agent_history(
            normalized_session_id,
            selected_agent,
        )

        updated_context = replace(
            customer_context,
            session_id=normalized_session_id,
        )

        self.history_service.add_message(
            normalized_session_id,
            "user",
            message,
        )

        result = self._dispatch_agent(
            framework=framework,
            selected_agent=selected_agent,
            message=message,
            agent_history=agent_history,
            customer_context=updated_context,
            session_id=normalized_session_id,
        )

        self.history_service.set_agent_selection(
            normalized_session_id,
            selected_agent,
        )

        # Do not save an assistant response while approval is pending.
        if result.requires_approval:
            return result

        self._save_completed_turn(
            session_id=normalized_session_id,
            selected_agent=selected_agent,
            message=message,
            response=result.response,
        )

        return result

    def resume_order(
        self,
        session_id: UUID,
        framework: AgentFramework,
        thread_id: str,
        customer_context: CustomerContext,
        original_message: str,
        approved: bool | None = None,
        decisions: list[dict[str, Any]] | None = None,
    ) -> ChatResult:
        """Resume a paused order workflow.

        Args:
            session_id: Original conversation identifier.
            framework: Framework used to start the order workflow.
            thread_id: Checkpoint thread ID returned by the initial request.
            customer_context: Authenticated customer context.
            original_message: Original customer order request.
            approved: Approval decision for the LangGraph implementation.
            decisions: Per-action decisions for the LangChain implementation.

        Returns:
            The next approval request or the completed order response.
        """
        normalized_session_id = str(session_id)

        updated_context = replace(
            customer_context,
            session_id=normalized_session_id,
        )

        if framework == "langchain":
            if not decisions:
                raise ValueError(
                    "Decisions are required to resume the LangChain order workflow."
                )

            agent_result = resume_langchain_order(
                thread_id=thread_id,
                decisions=decisions,
                customer_context=updated_context,
            )

        elif framework == "langgraph":
            if approved is None:
                raise ValueError(
                    "An approval decision is required for the LangGraph workflow."
                )

            agent_result = resume_order_agent(
                thread_id=thread_id,
                approved=approved,
                customer_context=updated_context,
            )

        else:
            raise ValueError(f"Unsupported agent framework: {framework}")

        result = self._build_order_result(
            agent_result=agent_result,
            thread_id=thread_id,
        )

        if result.requires_approval:
            return result

        self._save_completed_turn(
            session_id=normalized_session_id,
            selected_agent="order",
            message=original_message,
            response=result.response,
        )

        return result

    def _dispatch_agent(
        self,
        framework: AgentFramework,
        selected_agent: AgentName,
        message: str,
        agent_history: Sequence[AnyMessage],
        customer_context: CustomerContext,
        session_id: str,
    ) -> ChatResult:
        """Dispatch a message to the selected agent and framework."""

        if selected_agent == "order":
            return self._dispatch_order(
                framework=framework,
                message=message,
                agent_history=agent_history,
                customer_context=customer_context,
                session_id=session_id,
            )

        if framework == "langchain":
            response = self._dispatch_langchain(
                selected_agent=selected_agent,
                message=message,
                agent_history=agent_history,
            )

        elif framework == "langgraph":
            response = self._dispatch_langgraph(
                selected_agent=selected_agent,
                message=message,
                agent_history=agent_history,
            )

        else:
            raise ValueError(f"Unsupported agent framework: {framework}")

        return ChatResult(
            response=response,
            selected_agent=selected_agent,
        )

    def _dispatch_order(
        self,
        framework: AgentFramework,
        message: str,
        agent_history: Sequence[AnyMessage],
        customer_context: CustomerContext,
        session_id: str,
    ) -> ChatResult:
        """Start an order workflow using the selected framework."""

        # Generate a separate checkpoint thread for each new order workflow.
        thread_id = f"{session_id}:{framework}:order:{uuid4()}"

        if framework == "langchain":
            agent_result = start_langchain_order(
                prompt=message,
                thread_id=thread_id,
                history=agent_history,
                customer_context=customer_context,
            )

        elif framework == "langgraph":
            agent_result = start_order_agent(
                prompt=message,
                thread_id=thread_id,
                history=agent_history,
                customer_context=customer_context,
            )

        else:
            raise ValueError(f"Unsupported agent framework: {framework}")

        return self._build_order_result(
            agent_result=agent_result,
            thread_id=thread_id,
        )

    def _dispatch_langchain(
        self,
        selected_agent: AgentName,
        message: str,
        agent_history: Sequence[AnyMessage],
    ) -> str:
        """Run a non-order agent through LangChain."""

        if selected_agent == "cancellation":
            return langchain_cancel(
                message,
                agent_history,
            )

        if selected_agent == "enquiry":
            return langchain_enquiry(
                message,
                agent_history,
            )

        raise ValueError(f"Unsupported LangChain agent: {selected_agent}")

    def _dispatch_langgraph(
        self,
        selected_agent: AgentName,
        message: str,
        agent_history: Sequence[AnyMessage],
    ) -> str:
        """Run a non-order agent through LangGraph."""

        if selected_agent == "cancellation":
            return langgraph_cancel(
                message,
                agent_history,
            )

        if selected_agent == "enquiry":
            return langgraph_enquiry(
                message,
                agent_history,
            )

        raise ValueError(f"Unsupported LangGraph agent: {selected_agent}")

    @staticmethod
    def _build_order_result(
        agent_result: dict[str, Any],
        thread_id: str,
    ) -> ChatResult:
        """Convert a LangChain or LangGraph result into a ChatResult."""

        interrupts = agent_result.get("__interrupt__", [])

        if interrupts:
            approval_request = interrupts[0].value

            if not isinstance(approval_request, dict):
                raise ValueError("Invalid human approval request.")

            approval_request = ChatService._format_approval_request(
                approval_request
            )

            return ChatResult(
                response=None,
                selected_agent="order",
                requires_approval=True,
                approval_request=approval_request,
                thread_id=thread_id,
            )

        messages = agent_result.get("messages", [])

        if not messages:
            raise ValueError("The order agent returned no messages.")

        # Find the final AI message that contains a user-facing response.
        for message in reversed(messages):
            if isinstance(message, AIMessage) and not message.tool_calls:
                response = ChatService._extract_text(message)

                return ChatResult(
                    response=response,
                    selected_agent="order",
                    thread_id=thread_id,
                )

        raise ValueError("The order agent did not return a final AI response.")

    @staticmethod
    def _format_approval_request(
        approval_request: dict[str, Any],
    ) -> dict[str, Any]:
        """Replace internal product identifiers with readable product names."""

        formatted_request = dict(approval_request)

        product_data = AgentContextService().get_order_context()["products"]

        product_names = {
            str(product["product_id"]): product["product_name"]
            for product in product_data
        }

        # LangGraph and other custom implementations may use tool_calls.
        # LangChain HITL middleware commonly uses action_requests.
        for collection_name in ("tool_calls", "action_requests"):
            actions = approval_request.get(collection_name, [])

            if not isinstance(actions, list):
                continue

            formatted_actions = []

            for action in actions:
                if not isinstance(action, dict):
                    formatted_actions.append(action)
                    continue

                formatted_action = dict(action)

                # Support both common argument field names.
                argument_key = (
                    "arguments"
                    if isinstance(action.get("arguments"), dict)
                    else "args"
                )

                arguments = action.get(argument_key)

                if isinstance(arguments, dict) and "product_id" in arguments:
                    product_id = str(arguments["product_id"])

                    formatted_action[argument_key] = {
                        **arguments,
                        "product": product_names.get(
                            product_id,
                            "Product details unavailable",
                        ),
                    }

                    # Hide the internal product ID in the approval display.
                    formatted_action[argument_key].pop("product_id", None)

                formatted_actions.append(formatted_action)

            formatted_request[collection_name] = formatted_actions

        return formatted_request

    @staticmethod
    def _extract_text(message: AIMessage) -> str:
        """Extract text content from an AIMessage."""

        content = message.content

        if isinstance(content, str):
            if content.strip():
                return content

        elif isinstance(content, list):
            text_content = [
                item["text"]
                for item in content
                if isinstance(item, dict)
                and item.get("type") == "text"
                and item.get("text")
            ]

            if text_content:
                return "\n".join(text_content)

        raise ValueError("The agent returned no valid text response.")

    def _save_completed_turn(
        self,
        session_id: str,
        selected_agent: AgentName,
        message: str,
        response: str | None,
    ) -> None:
        """Persist a completed user and assistant turn."""

        if not response:
            raise ValueError("Cannot save an empty agent response.")

        self.history_service.add_agent_turn(
            session_id,
            selected_agent,
            message,
            response,
        )

        self.history_service.add_message(
            session_id,
            "assistant",
            response,
        )
