import json

import redis
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    message_to_dict,
    messages_from_dict,
)

AGENT_CHAT_HISTORY_KEY_PREFIX = "conversation:agent_history:"


class ConversationHistoryService:
    """Store and retrieve conversation history from Redis"""

    def __init__(self, redis_client: redis.Redis):
        """Initialize the conversation history service.

        Args:
            redis_client: Redis client instance.
        """
        self.redis = redis_client

    def _transcript_key(self, session_id: str) -> str:
        """Generate the chat transcript key."""
        return f"conversation:{session_id}:transcript"

    def _agent_key(self, session_id: str, agent: str) -> str:
        """Generate the agent history key."""
        return f"conversation:{session_id}:agent:{agent}"

    def _agent_selection_key(self, session_id: str) -> str:
        """Generate the selected agent key."""
        return f"conversation:{session_id}:selected_agent"

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """Save a message to the chat transcript"""
        key = self._transcript_key(session_id)
        message = {"role": role, "content": content}
        self.redis.rpush(key, json.dumps(message))

    def get_conversation(self, session_id: str) -> list[dict]:
        """Retrieve all messages displayed in the conversation."""
        key = self._transcript_key(session_id)

        messages = self.redis.lrange(key, 0, -1)

        return [json.loads(message) for message in messages]

    def add_agent_turn(
        self,
        session_id: str,
        agent: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Save a completed user and assistant interaction."""

        key = self._agent_key(session_id, agent)

        messages = [
            HumanMessage(content=user_message),
            AIMessage(content=assistant_message),
        ]

        pipeline = self.redis.pipeline()

        for message in messages:
            serialized_message = message_to_dict(message)

            pipeline.rpush(
                key,
                json.dumps(serialized_message),
            )

        pipeline.execute()

    def get_agent_history(
        self,
        session_id: str,
        agent: str,
    ) -> list[AnyMessage]:
        """Retrieve previous messages for a particular agent."""

        key = self._agent_key(session_id, agent)

        stored_messages = self.redis.lrange(key, 0, -1)

        serialized_messages = [json.loads(message) for message in stored_messages]

        messages = messages_from_dict(serialized_messages)
        history: list[AnyMessage] = []
        for message in messages:
            if not isinstance(message, (HumanMessage, AIMessage)):
                raise ValueError(
                    "Stored agent history contains an unsupported message."
                )
            history.append(message)

        return history

    def set_agent_selection(self, session_id: str, agent: str) -> None:
        """Persist the agent selected for a conversation."""
        self.redis.set(self._agent_selection_key(session_id), agent)

    def get_agent_selection(self, session_id: str) -> str | None:
        """Retrieve the selected agent for a conversation."""
        agent = self.redis.get(self._agent_selection_key(session_id))
        if isinstance(agent, bytes):
            return agent.decode("utf-8")
        return agent

    def clear_history(self, session_id: str) -> None:
        """Delete all conversation data belonging to a session."""

        transcript_key = self._transcript_key(session_id)

        pipeline = self.redis.pipeline()
        pipeline.delete(
            transcript_key,
            f"{AGENT_CHAT_HISTORY_KEY_PREFIX}{session_id}",
            self._agent_selection_key(session_id),
            self._agent_key(session_id, "order"),
            self._agent_key(session_id, "cancellation"),
            self._agent_key(session_id, "enquiry"),
        )
        pipeline.execute()
