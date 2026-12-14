"""API endpoints for customer chat and human approval."""

import logging
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.config.config import settings
from app.constants.constants import AgentFramework, AgentName
from app.database.redis import get_redis_client
from app.runtime_context import CustomerContext
from app.services.chat_service import ChatResult, ChatService
from app.services.conversation_history import ConversationHistoryService

router = APIRouter(tags=["Ask"])
logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    """Request payload for the chat endpoint."""

    session_id: UUID
    message: str = Field(min_length=1)
    customer_context: CustomerContext
    framework: AgentFramework = "langgraph"

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        """Reject messages containing only whitespace."""

        message = value.strip()

        if not message:
            raise ValueError("Message must not be blank.")

        return message


class AskResponse(BaseModel):
    """Response payload for the chat endpoint."""

    response: str | None = None
    selected_agent: AgentName
    framework: AgentFramework
    requires_approval: bool = False
    approval_request: dict[str, Any] | None = None
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    """Request payload for resuming a paused order workflow."""

    session_id: UUID
    framework: AgentFramework
    thread_id: str = Field(min_length=1)
    customer_context: CustomerContext
    original_message: str = Field(min_length=1)

    # Used by LangGraph.
    approved: bool | None = None

    # Used by LangChain HumanInTheLoopMiddleware.
    decisions: list[dict[str, Any]] | None = None

    @field_validator("thread_id")
    @classmethod
    def reject_blank_thread_id(cls, value: str) -> str:
        """Reject blank checkpoint thread IDs."""

        thread_id = value.strip()

        if not thread_id:
            raise ValueError("Thread ID must not be blank.")

        return thread_id

    @field_validator("original_message")
    @classmethod
    def reject_blank_original_message(cls, value: str) -> str:
        """Reject blank original messages."""

        message = value.strip()

        if not message:
            raise ValueError("Original message must not be blank.")

        return message


def get_chat_service() -> ChatService:
    """Create a ChatService with Redis conversation history."""

    history_service = ConversationHistoryService(get_redis_client(settings.REDIS_URL))

    return ChatService(history_service)


def build_ask_response(
    result: ChatResult,
    framework: AgentFramework,
) -> AskResponse:
    """Convert ChatResult into an API response."""

    return AskResponse(
        response=result.response,
        selected_agent=result.selected_agent,
        framework=framework,
        requires_approval=result.requires_approval,
        approval_request=result.approval_request,
        thread_id=result.thread_id,
    )


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Execute the selected agent and return its result."""

    try:
        chat_service = get_chat_service()

        result = chat_service.process(
            session_id=request.session_id,
            message=request.message,
            customer_context=request.customer_context,
            framework=request.framework,
        )

        return build_ask_response(
            result=result,
            framework=request.framework,
        )

    except ValueError as error:
        logger.exception("Invalid request while processing ask request")

        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Unexpected error while processing ask request")

        raise HTTPException(
            status_code=500,
            detail="Error while processing the chat request.",
        ) from error


@router.post("/ask/approval", response_model=AskResponse)
def approve_order(request: ApprovalRequest) -> AskResponse:
    """Resume a paused order workflow after human review."""

    try:
        chat_service = get_chat_service()

        result = chat_service.resume_order(
            session_id=request.session_id,
            framework=request.framework,
            thread_id=request.thread_id,
            customer_context=request.customer_context,
            original_message=request.original_message,
            approved=request.approved,
            decisions=request.decisions,
        )

        return build_ask_response(
            result=result,
            framework=request.framework,
        )

    except ValueError as error:
        logger.exception("Invalid request while resuming order workflow")

        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Unexpected error while resuming order workflow")

        raise HTTPException(
            status_code=500,
            detail="Error while resuming the order workflow.",
        ) from error
