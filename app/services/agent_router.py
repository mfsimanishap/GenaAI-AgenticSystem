from typing import cast

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.constants.constants import (
    VALID_AGENTS,
    AgentName,
)
from app.llm.llm_factory import GeminiProvider
from app.prompt.prompt import PromptManager


class AgentRouter:
    """Choose the most appropriate agent from a user's request."""

    def route(
        self,
        prompt: str,
        previous_agent: str | None = None,
    ) -> AgentName:
        if previous_agent not in VALID_AGENTS:
            previous_agent = None

        normalized_previous_agent = cast(
            AgentName | None,
            previous_agent,
        )

        previous_hint = (
            f'The conversation is currently using the "{normalized_previous_agent}" agent.'
            if normalized_previous_agent
            else "This is the first request in the conversation."
        )

        system_prompt = PromptManager.get_agent_router_prompt(previous_hint)

        try:
            response = (
                GeminiProvider()
                .get_llm()
                .invoke(
                    [
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=prompt),
                    ]
                )
            )

            if isinstance(response, AIMessage):
                content = response.content

                if isinstance(content, str):
                    classified = content.strip().lower()

                elif isinstance(content, list):
                    classified = (
                        " ".join(
                            item.get("text", "")
                            for item in content
                            if isinstance(item, dict)
                        )
                        .strip()
                        .lower()
                    )

                else:
                    classified = ""

                if classified in VALID_AGENTS:
                    return cast(AgentName, classified)

        except Exception:
            raise Exception("Failed to classify the request with Gemini")

        return normalized_previous_agent or "enquiry"
