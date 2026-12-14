import sys
from pathlib import Path
from uuid import UUID, uuid4

import requests
import streamlit as st

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.config.config import settings
from app.database.redis import get_redis_client
from app.runtime_context import CustomerContext
from app.services.conversation_history import ConversationHistoryService

st.set_page_config(
    page_title="Agentic Order Management",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Agentic Order Management")


def get_customer_context_payload(
    context: CustomerContext | dict | None = None,
) -> dict:
    """Return the authenticated customer's context for the API."""

    if context is None:
        context = st.session_state.get("customer_context")

    if context is None:
        raise ValueError("A customer must be logged in before starting a chat.")

    if isinstance(context, CustomerContext):
        customer_id = context.customer_id
        customer_name = context.customer_name
        customer_email = context.customer_email
    elif isinstance(context, dict):
        customer_id = context.get("customer_id")
        customer_name = context.get("customer_name")
        customer_email = context.get("customer_email")
    else:
        raise TypeError("The stored customer context is invalid.")

    if customer_id is None or not customer_name or not customer_email:
        raise ValueError("The stored customer context is incomplete.")

    return {
        "customer_id": customer_id,
        "customer_name": customer_name,
        "customer_email": customer_email,
    }


def display_api_error(exc: requests.HTTPError) -> None:
    """Display an API error returned by the backend."""

    error_response = exc.response

    if error_response is None:
        st.error("The request could not be completed.")
        return

    try:
        detail = error_response.json().get(
            "detail",
            "The request could not be completed.",
        )
    except (AttributeError, ValueError):
        detail = "The request could not be completed."

    st.error(detail)


def process_chat_response(payload: dict, original_message: str) -> None:
    """Process a normal response or a human approval request."""

    if payload.get("requires_approval"):
        st.session_state.pending_approval = {
            "approval_request": payload.get("approval_request"),
            "original_message": original_message,
            "thread_id": payload.get("thread_id"),
        }
        return

    response = payload.get("response")

    if not isinstance(response, str) or not response.strip():
        raise ValueError("The chat service returned an empty response.")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
        }
    )


def resume_order_agent(approved: bool) -> None:
    """Resume the paused LangGraph order agent."""

    pending = st.session_state.pending_approval

    try:
        result = requests.post(
            f"{settings.API_URL.rstrip('/')}/ask/approval",
            json={
                "session_id": session_id,
                "approved": approved,
                "customer_context": get_customer_context_payload(),
                "original_message": pending["original_message"],
            },
            timeout=120,
        )

        result.raise_for_status()
        payload = result.json()

        process_chat_response(
            payload,
            pending["original_message"],
        )

        if not payload.get("requires_approval"):
            st.session_state.pending_approval = None

        st.rerun()

    except requests.HTTPError as exc:
        display_api_error(exc)

    except requests.RequestException:
        st.error("Could not reach the chat service.")

    except (KeyError, TypeError, ValueError):
        st.error("The chat service returned an invalid response.")


@st.cache_resource
def get_conversation_history_service() -> ConversationHistoryService:
    return ConversationHistoryService(get_redis_client(settings.REDIS_HOST_URL))


history_service = get_conversation_history_service()


requested_session_id = st.query_params.get("session_id", "")

try:
    session_id = str(UUID(requested_session_id))
except ValueError:
    session_id = str(uuid4())
    st.query_params["session_id"] = session_id


if "pending_approval" not in st.session_state:
    st.session_state.pending_approval = None


customer_context = st.session_state.get("customer_context")

with st.sidebar:
    st.header("Agent Configuration")

    framework = st.selectbox(
        "Agent framework",
        options=("langgraph", "langchain"),
        format_func=str.title,
    )

    if customer_context is None:
        st.subheader("Customer Login")

        with st.form("customer_login"):
            customer_name = st.text_input("Customer name")
            email = st.text_input("Email")
            login_submitted = st.form_submit_button("Login")

        if login_submitted:
            try:
                response = requests.post(
                    f"{settings.API_URL.rstrip('/')}/auth/login",
                    json={
                        "customer_name": customer_name.strip(),
                        "email": email.strip(),
                    },
                    timeout=10,
                )

                response.raise_for_status()

                customer_context = CustomerContext(**response.json())
                st.session_state.customer_context = customer_context

                st.rerun()

            except requests.HTTPError as exc:
                display_api_error(exc)

            except requests.RequestException:
                st.error("Could not reach the customer context service.")

            except (TypeError, ValueError):
                st.error("The service returned an invalid customer context.")

    else:
        st.caption(
            f"Current customer: {customer_context.customer_name} "
            f"({customer_context.customer_email})"
        )

    if st.button("New conversation"):
        st.session_state.pending_approval = None
        st.query_params["session_id"] = str(uuid4())
        st.rerun()


if customer_context is None:
    st.info("Log in with your customer name and email to start the conversation.")
    st.stop()


if st.session_state.get("history_session_id") != session_id:

    messages = history_service.get_conversation(session_id)

    if not messages:
        messages = [
            {
                "role": "assistant",
                "content": (
                    "Welcome! Tell me what you need: place or update an order, "
                    "cancel an existing order, or ask about a product."
                ),
            }
        ]

        history_service.add_message(
            session_id,
            messages[0]["role"],
            messages[0]["content"],
        )

    st.session_state.history_session_id = session_id
    st.session_state.messages = messages


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


pending = st.session_state.pending_approval

if pending is not None:

    approval_request = pending.get("approval_request") or {}

    st.warning(
        approval_request.get(
            "message",
            "Human approval is required before executing this operation.",
        )
    )

    st.subheader("Operation requiring approval")

    tool_calls = approval_request.get("tool_calls", [])

    for index, tool_call in enumerate(tool_calls, start=1):
        arguments = tool_call.get("arguments", {})
        tool_name = tool_call.get("name", "Unknown tool").replace(
            "_",
            " ",
        ).title()
        product_name = (
            arguments.get("product")
            if isinstance(arguments, dict)
            else None
        )
        title = f"{index}. {tool_name}"

        if isinstance(product_name, str) and product_name:
            title = f"{title} - {product_name}"

        with st.expander(
            title,
            expanded=True,
        ):
            if isinstance(arguments, dict):
                for name, value in arguments.items():
                    if name != "product_id":
                        st.write(f"**{name.replace('_', ' ').title()}:** {value}")
            else:
                st.write("Operation details are unavailable.")

    st.write("Do you approve this operation?")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Approve", type="primary", use_container_width=True):
            resume_order_agent(approved=True)

    with col2:
        if st.button("Reject", use_container_width=True):
            resume_order_agent(approved=False)


prompt = st.chat_input(
    "Enter your request",
    disabled=pending is not None,
)

if prompt:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        try:
            result = requests.post(
                f"{settings.API_URL.rstrip('/')}/ask",
                json={
                    "session_id": session_id,
                    "message": prompt,
                    "framework": framework,
                    "customer_context": get_customer_context_payload(),
                },
                timeout=120,
            )

            result.raise_for_status()

            payload = result.json()

            payload = result.json()

            process_chat_response(payload, prompt)

            if payload.get("requires_approval"):
                st.rerun()

            st.write(payload["response"])

        except requests.HTTPError as exc:
            display_api_error(exc)

        except requests.RequestException:
            st.error("Could not reach the chat service.")

        except (KeyError, TypeError, ValueError) as exc:
            st.error(f"Invalid response: {type(exc).__name__}: {exc}")
