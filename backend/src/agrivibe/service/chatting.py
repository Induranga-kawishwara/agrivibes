from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.store.base import BaseStore

from agrivibe.agents.orchestrator.clarification import check_clarification_needed
from agrivibe.agents.orchestrator.memory import FarmerContext
from agrivibe.core.guardrails import PROMPT_INJECTION, REFUSAL, record, redact_pii, start_recording
from agrivibe.core.language import LanguageLayer, detect_language
from agrivibe.core.tracing import Observability, run_config
from agrivibe.models.chat import ChatResponse
from agrivibe.service.answering import current_turn


def tools_called(messages: list[BaseMessage]) -> list[str]:
    """Lists the tools the orchestrator called, in order."""
    return [call["name"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]


class ChatService:
    """Runs the farmer's messages through the orchestrator.

    Around the agent graph, in the order a message meets them:
    1. Language Layer (Case 7): detect the language, translate to English.
    2. Prompt-injection check (Case 3): refuse before any model sees the message.
    3. Ask First (Case 5): ask one short question when a needed detail is missing.
    4. The orchestrator and its specialists.
    5. Translate the answer back, check its numbers, and redact NIC and phone numbers.
    """

    def __init__(
        self,
        orchestrator,
        tracer: BaseCallbackHandler | None = None,
        observability: Observability | None = None,
        tags: list[str] | None = None,
        store: BaseStore | None = None,
        ask_first: bool = False,
        max_clarifications: int = 2,
        language_layer: LanguageLayer | None = None,
        guardrails_enabled: bool = True,
    ):
        self.orchestrator = orchestrator
        self.tracer = tracer
        self.observability = observability
        self.tags = tags or []
        self.store = store
        self.ask_first = ask_first
        self.max_clarifications = max_clarifications
        self.language_layer = language_layer
        self.guardrails_enabled = guardrails_enabled
        # Ask First: the thread's open question, until the farmer has answered it. In memory: a restart
        # mid-question means the next message starts fresh (documented limitation).
        self._pending: dict[str, dict] = {}

    def _saved_farm(self, user_id: str) -> dict | None:
        if self.store is None:
            return None
        saved = self.store.get(("farmers", user_id), "farm")
        return saved.value if saved else None

    async def _localise(self, english: str, language: str) -> str:
        if self.language_layer is None or language == "en":
            return english
        return await self.language_layer.from_english(english, language)

    async def chat(self, message: str, user_id: str, thread_id: str | None = None) -> ChatResponse:
        """Sends one message to the orchestrator and returns its reply."""
        thread_id = thread_id or str(uuid4())
        trace_id, tracer = None, self.tracer
        if self.observability is not None:
            trace_id, tracer = self.observability.new_trace()
        events = start_recording()
        shown_message = redact_pii(message) if self.guardrails_enabled else message

        def reply(answer: str, status: str = "answered", language: str = "en", result: dict | None = None):
            if self.observability is not None and trace_id is not None:
                self.observability.record_events(trace_id, events)
            result = result or {}
            findings = result.get("findings") or {}
            return ChatResponse(
                message=shown_message,
                user_id=user_id,
                thread_id=thread_id,
                answer=redact_pii(answer) if self.guardrails_enabled else answer,
                tools_called=tools_called(current_turn(result["messages"])) if result else [],
                requirements=result.get("requirements"),
                findings=findings,
                sources=findings.get("knowledge", {}).get("sources", []),
                trace_id=trace_id,
                guardrails=sorted({name for name, _ in events}),
                missing=result.get("missing") or [],
                status=status,
                language=language,
            )

        # Case 3: checked on the raw text first, so an attack is refused before it reaches the translator.
        if self.guardrails_enabled and PROMPT_INJECTION.search(message):
            record("prompt_injection", "input matched prompt-injection check")
            return reply(REFUSAL)

        language = detect_language(message) if self.language_layer is not None else "en"
        english = await self.language_layer.to_english(message, language) if language != "en" else message

        # Case 3 again, on the translation: an attack written in Sinhala only shows up in English.
        if self.guardrails_enabled and english is not message and PROMPT_INJECTION.search(english):
            record("prompt_injection", "translated input matched prompt-injection check")
            return reply(await self._localise(REFUSAL, language), language=language)

        # Case 5: ask before any specialist runs.
        if self.ask_first:
            pending = self._pending.get(thread_id)
            question, slots, qtype, asked_for = check_clarification_needed(
                english,
                saved_farm=self._saved_farm(user_id),
                prior_slots=pending["slots"] if pending else None,
                prior_question_type=pending["qtype"] if pending else None,
                clarification_count=pending["count"] if pending else 0,
                max_clarifications=self.max_clarifications,
                asked_for=pending["asked_for"] if pending else None,
            )
            if question is not None:
                self._pending[thread_id] = {
                    "slots": slots,
                    "qtype": qtype,
                    "asked_for": asked_for,
                    "count": (pending["count"] if pending else 0) + 1,
                    "original": pending["original"] if pending else english,
                    "replies": [*(pending["replies"] if pending else []), english] if pending else [],
                }
                return reply(await self._localise(question, language), "needs_clarification", language)
            if pending is not None:
                self._pending.pop(thread_id, None)
                answers = "; ".join([*pending["replies"], english])
                english = f"{pending['original']}\n(The farmer's answers to your questions: {answers})"

        result = await self.orchestrator.ainvoke(
            {"messages": [{"role": "user", "content": english}], "findings": {}, "missing": []},
            run_config("chat", thread_id, tracer, user_id, self.tags),
            context=FarmerContext(user_id=user_id),
        )
        answer = await self._localise(result["messages"][-1].text, language)
        return reply(answer, language=language, result=result)
