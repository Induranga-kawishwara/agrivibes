from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.store.base import BaseStore

from agrivibe.agents.orchestrator.clarification import QuestionType, check_clarification_needed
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
    """Runs the farmer's messages through the orchestrator."""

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
        # Per-thread Ask First state (Case 5)
        self._pending: dict[str, dict] = {}

    def _saved_farm(self, user_id: str) -> dict | None:
        if self.store is None:
            return None
        saved = self.store.get(("farmers", user_id), "farm")
        return saved.value if saved else None

    async def chat(self, message: str, user_id: str, thread_id: str | None = None) -> ChatResponse:
        """Sends one message to the orchestrator and returns its reply."""
        thread_id = thread_id or str(uuid4())
        trace_id, tracer = None, self.tracer
        if self.observability is not None:
            trace_id, tracer = self.observability.new_trace()
        events = start_recording()

        language = detect_language(message) if self.language_layer is not None else "en"
        english_message = (
            await self.language_layer.to_english(message, language)
            if self.language_layer is not None and language != "en"
            else message
        )

        # Case 3: deterministic prompt-injection check before Ask First or any model call
        if self.guardrails_enabled and PROMPT_INJECTION.search(english_message):
            record("prompt_injection", "input matched prompt-injection check")
            if self.observability is not None and trace_id is not None:
                self.observability.record_events(trace_id, events)
            return ChatResponse(
                message=message,
                user_id=user_id,
                thread_id=thread_id,
                answer=REFUSAL,
                tools_called=[],
                requirements=None,
                findings={},
                trace_id=trace_id,
                guardrails=sorted({name for name, _ in events}),
                missing=[],
                status="ok",
                language=language,
            )

        # Case 5: Ask First clarification gate before any specialist runs
        if self.ask_first:
            pending = self._pending.get(thread_id)
            prior_slots = pending["slots"] if pending else None
            prior_qtype: QuestionType | None = pending["qtype"] if pending else None
            count = pending["count"] if pending else 0
            question, slots, qtype = check_clarification_needed(
                english_message,
                saved_farm=self._saved_farm(user_id),
                prior_slots=prior_slots,
                prior_question_type=prior_qtype,
                clarification_count=count,
                max_clarifications=self.max_clarifications,
            )
            if question is not None:
                orig_msg = pending["original_message"] if pending else english_message
                self._pending[thread_id] = {
                    "slots": slots,
                    "qtype": qtype,
                    "count": count + 1,
                    "original_message": orig_msg,
                }
                reply_q = (
                    await self.language_layer.from_english(question, language)
                    if self.language_layer is not None and language != "en"
                    else question
                )
                if self.observability is not None and trace_id is not None:
                    self.observability.record_events(trace_id, events)
                return ChatResponse(
                    message=message,
                    user_id=user_id,
                    thread_id=thread_id,
                    answer=redact_pii(reply_q),
                    tools_called=[],
                    requirements=None,
                    findings={},
                    trace_id=trace_id,
                    guardrails=sorted({name for name, _ in events}),
                    missing=[],
                    status="needs_clarification",
                    language=language,
                )
            if pending is not None:
                english_message = f"{pending['original_message']}\nFarmer clarification: {english_message}"
                self._pending.pop(thread_id, None)

        result = await self.orchestrator.ainvoke(
            {"messages": [{"role": "user", "content": english_message}], "findings": {}, "missing": []},
            run_config("chat", thread_id, tracer, user_id, self.tags),
            context=FarmerContext(user_id=user_id),
        )
        raw_answer = result["messages"][-1].text
        final_answer = (
            await self.language_layer.from_english(raw_answer, language)
            if self.language_layer is not None and language != "en"
            else raw_answer
        )
        if self.guardrails_enabled:
            final_answer = redact_pii(final_answer)

        if self.observability is not None and trace_id is not None:
            self.observability.record_events(trace_id, events)
        return ChatResponse(
            message=message,
            user_id=user_id,
            thread_id=thread_id,
            answer=final_answer,
            tools_called=tools_called(current_turn(result["messages"])),
            requirements=result.get("requirements"),
            findings=result.get("findings") or {},
            trace_id=trace_id,
            guardrails=sorted({name for name, _ in events}),
            missing=result.get("missing") or [],
            status="ok",
            language=language,
        )
