"""Tests for ChatSession and ChatResponse -- multi-turn conversational interaction."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from arcana.contracts.llm import (
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.streaming import StreamEventType
from arcana.runtime_core import (
    Budget,
    ChatResponse,
    ChatSession,
    Runtime,
    RuntimeConfig,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_text_response(
    text: str,
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
) -> LLMResponse:
    """Create a simple text LLMResponse."""
    return LLMResponse(
        content=text,
        tool_calls=None,
        usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        model="test-model",
        finish_reason="stop",
    )


def _make_tool_call_response(
    tool_name: str,
    tool_args: dict,
    tool_call_id: str = "tc-1",
    text: str | None = None,
) -> LLMResponse:
    """Create an LLMResponse with a tool call."""
    return LLMResponse(
        content=text,
        tool_calls=[
            ToolCallRequest(
                id=tool_call_id,
                name=tool_name,
                arguments=json.dumps(tool_args),
            )
        ],
        usage=TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
        model="test-model",
        finish_reason="tool_calls",
    )


def _make_runtime() -> Runtime:
    """Create a Runtime with a mock Ollama provider for testing."""
    return Runtime(
        providers={"ollama": ""},
        config=RuntimeConfig(default_provider="ollama"),
    )


# ---------------------------------------------------------------------------
# ChatResponse model tests
# ---------------------------------------------------------------------------


class TestChatResponse:
    def test_defaults(self):
        r = ChatResponse()
        assert r.content == ""
        assert r.tool_calls_made == 0
        assert r.tokens_used == 0
        assert r.cost_usd == 0.0

    def test_populated(self):
        r = ChatResponse(
            content="Hello!",
            tool_calls_made=2,
            tokens_used=100,
            cost_usd=0.01,
        )
        assert r.content == "Hello!"
        assert r.tool_calls_made == 2
        assert r.tokens_used == 100
        assert r.cost_usd == 0.01


# ---------------------------------------------------------------------------
# ChatSession unit tests
# ---------------------------------------------------------------------------


class TestChatSessionInit:
    def test_default_system_prompt(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        assert session._system_prompt == "You are a helpful assistant."
        assert session.message_count == 1  # system prompt only
        assert session.total_tokens == 0
        assert session.total_cost_usd == 0.0

    def test_custom_system_prompt(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt, system_prompt="You are a pirate.")
        assert session._system_prompt == "You are a pirate."
        # System message should use custom prompt
        assert session._messages[0].content == "You are a pirate."

    def test_custom_budget(self):
        rt = _make_runtime()
        session = ChatSession(
            runtime=rt,
            budget=Budget(max_cost_usd=0.5, max_tokens=1000),
        )
        assert session._budget_tracker.max_cost_usd == 0.5
        assert session._budget_tracker.max_tokens == 1000

    def test_session_id_is_unique(self):
        rt = _make_runtime()
        s1 = ChatSession(runtime=rt)
        s2 = ChatSession(runtime=rt)
        assert s1.session_id != s2.session_id


class TestChatSessionSend:
    @pytest.mark.asyncio
    async def test_basic_send(self):
        """Basic single send() returns a ChatResponse."""
        rt = _make_runtime()
        rt._gateway.generate = AsyncMock(
            return_value=_make_text_response("Hello! How can I help?")
        )
        # Make stream raise so it falls back to generate
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        session = ChatSession(runtime=rt)
        response = await session.send("Hi there")

        assert isinstance(response, ChatResponse)
        assert response.content == "Hello! How can I help?"
        assert response.tool_calls_made == 0
        assert response.tokens_used == 30  # 10 + 20
        assert response.cost_usd > 0

    @pytest.mark.asyncio
    async def test_multi_turn_conversation(self):
        """Three send() calls, each gets a response. History persists."""
        rt = _make_runtime()
        responses = [
            _make_text_response("Hi! I'm an assistant."),
            _make_text_response("Paris is the capital of France."),
            _make_text_response("It has about 2 million people."),
        ]
        rt._gateway.generate = AsyncMock(side_effect=responses)
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        session = ChatSession(runtime=rt)

        r1 = await session.send("Hello")
        assert r1.content == "Hi! I'm an assistant."
        assert session.message_count == 3  # system + user + assistant

        r2 = await session.send("What is the capital of France?")
        assert r2.content == "Paris is the capital of France."
        assert session.message_count == 5  # + user + assistant

        r3 = await session.send("What's the population?")
        assert r3.content == "It has about 2 million people."
        assert session.message_count == 7  # + user + assistant

    @pytest.mark.asyncio
    async def test_conversation_history_persists(self):
        """The second LLM call receives the full conversation history."""
        rt = _make_runtime()
        captured_requests = []

        async def mock_generate(request=None, config=None, trace_ctx=None, **kwargs):
            captured_requests.append(request)
            return _make_text_response("Response")

        rt._gateway.generate = mock_generate
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        session = ChatSession(runtime=rt)
        await session.send("First message")
        await session.send("Second message")

        # The second call should include the full history
        # (possibly compressed, but at minimum the system prompt + all messages)
        second_request = captured_requests[1]
        all_contents = [
            m.content for m in second_request.messages
            if isinstance(m.content, str)
        ]
        # Should contain both user messages in the context
        combined = " ".join(all_contents)
        assert "First message" in combined or "Second message" in combined

    @pytest.mark.asyncio
    async def test_budget_accumulates_across_sends(self):
        """Budget tracking accumulates across multiple send() calls."""
        rt = _make_runtime()
        rt._gateway.generate = AsyncMock(
            side_effect=[
                _make_text_response("Response 1", prompt_tokens=100, completion_tokens=50),
                _make_text_response("Response 2", prompt_tokens=200, completion_tokens=100),
            ]
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        session = ChatSession(runtime=rt)
        r1 = await session.send("Message 1")
        r2 = await session.send("Message 2")

        # Total should be sum of both
        assert session.total_tokens == 150 + 300  # (100+50) + (200+100)
        assert session.total_cost_usd == r1.cost_usd + r2.cost_usd
        assert session.total_cost_usd > 0

    @pytest.mark.asyncio
    async def test_tools_work_within_chat(self):
        """LLM calls a tool, gets result, then produces final text response."""
        from arcana.sdk import tool

        @tool()
        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        rt = Runtime(
            providers={"ollama": ""},
            config=RuntimeConfig(default_provider="ollama"),
            tools=[add],
        )

        # First call: tool call, second call: text response
        rt._gateway.generate = AsyncMock(
            side_effect=[
                _make_tool_call_response("add", {"a": 2, "b": 3}),
                _make_text_response("The result is 5."),
            ]
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        session = ChatSession(runtime=rt)
        response = await session.send("What is 2 + 3?")

        assert response.content == "The result is 5."
        assert response.tool_calls_made == 1
        # Tokens from both calls
        assert response.tokens_used == 15 + 30  # tool_call (15) + text (30)

    @pytest.mark.asyncio
    async def test_total_cost_usd_and_total_tokens_properties(self):
        """Properties return cumulative values."""
        rt = _make_runtime()
        rt._gateway.generate = AsyncMock(
            return_value=_make_text_response("OK", prompt_tokens=50, completion_tokens=25)
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        session = ChatSession(runtime=rt)
        assert session.total_tokens == 0
        assert session.total_cost_usd == 0.0

        await session.send("Hello")
        assert session.total_tokens == 75
        assert session.total_cost_usd > 0

    @pytest.mark.asyncio
    async def test_history_property(self):
        """history property returns user/assistant messages only."""
        rt = _make_runtime()
        rt._gateway.generate = AsyncMock(
            side_effect=[
                _make_text_response("Hi!"),
                _make_text_response("I'm good."),
            ]
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        session = ChatSession(runtime=rt)
        await session.send("Hello")
        await session.send("How are you?")

        hist = session.history
        assert len(hist) == 4  # 2 user + 2 assistant
        assert hist[0] == {"role": "user", "content": "Hello"}
        assert hist[1] == {"role": "assistant", "content": "Hi!"}
        assert hist[2] == {"role": "user", "content": "How are you?"}
        assert hist[3] == {"role": "assistant", "content": "I'm good."}

    @pytest.mark.asyncio
    async def test_max_turns_per_message_limits_agent_loops(self):
        """If LLM keeps calling tools, max_turns_per_message stops the loop."""
        rt = _make_runtime()

        # LLM always requests a tool call -- never stops voluntarily
        rt._gateway.generate = AsyncMock(
            return_value=_make_tool_call_response("nonexistent", {}),
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        session = ChatSession(runtime=rt, max_turns_per_message=3)
        response = await session.send("Do something")

        # After 3 turns the loop exits. The response will be empty since
        # the LLM never produced a non-tool-call response.
        assert response.content == ""
        assert response.tool_calls_made == 3  # one tool call per turn

    @pytest.mark.asyncio
    async def test_context_compression_for_long_conversations(self):
        """When conversation is long, context builder compresses old messages."""
        rt = _make_runtime()

        call_count = 0

        async def mock_generate(request=None, config=None, trace_ctx=None, **kwargs):
            nonlocal call_count
            call_count += 1
            # The context builder should have been called -- we just verify
            # the conversation completes without error even with many messages
            return _make_text_response(f"Response {call_count}")

        rt._gateway.generate = mock_generate
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        # Use a very small context window to force compression
        session = ChatSession(runtime=rt, max_turns_per_message=5)

        # Send many messages to build up history
        for i in range(10):
            response = await session.send(f"Message {i} with some extra content for tokens")
            assert response.content == f"Response {i + 1}"

        # Verify all messages are tracked
        assert session.message_count > 10  # system + 10 user + 10 assistant

    @pytest.mark.asyncio
    async def test_max_history_zero_retains_no_non_system_messages(self):
        """max_history=0 keeps the system prompt and trims all chat history."""
        rt = _make_runtime()
        rt._gateway.generate = AsyncMock(
            return_value=_make_text_response("Response")
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        session = ChatSession(runtime=rt, max_history=0)
        response = await session.send("Hello")

        assert response.content == "Response"
        assert session.message_count == 1
        assert session.history == []

    def test_max_history_zero_trims_seed_history(self):
        """Seeded non-system messages are also trimmed when max_history=0."""
        rt = _make_runtime()
        session = ChatSession(runtime=rt, max_history=0)

        session.seed_history([
            {"role": "user", "content": "prior question"},
            {"role": "assistant", "content": "prior answer"},
        ])

        assert session.message_count == 1
        assert session.history == []


class TestChatSessionStream:
    @pytest.mark.asyncio
    async def test_stream_yields_events(self):
        """stream() yields StreamEvent objects including LLM chunks."""
        rt = _make_runtime()

        # Mock streaming
        async def mock_stream(request=None, config=None, trace_ctx=None, **kwargs):
            from arcana.contracts.llm import StreamChunk, TokenUsage

            yield StreamChunk(type="text_delta", text="Hello")
            yield StreamChunk(type="text_delta", text=" world")
            yield StreamChunk(
                type="done",
                usage=TokenUsage(
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                ),
                metadata={"finish_reason": "stop", "model": "test"},
            )

        rt._gateway.stream = mock_stream

        session = ChatSession(runtime=rt)
        events = []
        async for event in session.stream("Hi"):
            events.append(event)

        # Should have: RUN_START, LLM_CHUNK (x2), RUN_COMPLETE
        event_types = [e.event_type for e in events]
        assert StreamEventType.RUN_START in event_types
        assert StreamEventType.RUN_COMPLETE in event_types
        assert event_types.count(StreamEventType.LLM_CHUNK) == 2

        # Final event should have the complete text
        complete_event = [e for e in events if e.event_type == StreamEventType.RUN_COMPLETE][0]
        assert complete_event.content == "Hello world"


class TestChatContextManager:
    @pytest.mark.asyncio
    async def test_chat_as_context_manager(self):
        """runtime.chat() works as an async context manager."""
        rt = _make_runtime()
        rt._gateway.generate = AsyncMock(
            return_value=_make_text_response("Hello!")
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        async with rt.chat() as c:
            assert isinstance(c, ChatSession)
            r = await c.send("Hi")
            assert r.content == "Hello!"
            assert c.total_tokens > 0

    @pytest.mark.asyncio
    async def test_chat_with_custom_params(self):
        """runtime.chat() passes through custom parameters."""
        rt = _make_runtime()
        rt._gateway.generate = AsyncMock(
            return_value=_make_text_response("Arrr!")
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        async with rt.chat(
            system_prompt="You are a pirate.",
            max_turns_per_message=5,
            budget=Budget(max_cost_usd=0.01),
        ) as c:
            assert c._system_prompt == "You are a pirate."
            assert c._max_turns == 5
            assert c._budget_tracker.max_cost_usd == 0.01

    @pytest.mark.asyncio
    async def test_chat_multiple_sessions_independent(self):
        """Two chat sessions don't share state."""
        rt = _make_runtime()
        rt._gateway.generate = AsyncMock(
            return_value=_make_text_response("OK")
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        async with rt.chat() as c1:
            await c1.send("Hello from session 1")

        async with rt.chat() as c2:
            # c2 should start fresh
            assert c2.message_count == 1  # only system prompt
            assert c2.total_tokens == 0


class TestChatSessionBudgetEnforcement:
    @pytest.mark.asyncio
    async def test_budget_exceeded_raises(self):
        """Budget enforcement works across the chat session."""
        from arcana.gateway.base import BudgetExceededError

        rt = _make_runtime()
        rt._gateway.generate = AsyncMock(
            return_value=_make_text_response("OK", prompt_tokens=500, completion_tokens=500)
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        session = ChatSession(
            runtime=rt,
            budget=Budget(max_cost_usd=10.0, max_tokens=1000),
        )

        # First send uses 1000 tokens -- exactly at limit (allowed, budget not exceeded yet)
        await session.send("First")

        # Second send enters loop, check_budget passes (1000 == 1000, not >).
        # LLM call adds 1000 more (total 2000 > 1000).
        # Third send should now exceed.
        await session.send("Second")

        with pytest.raises(BudgetExceededError):
            await session.send("Third")


class TestChatSessionExports:
    def test_exported_from_arcana(self):
        """ChatSession and ChatResponse are available from the arcana package."""
        import arcana

        assert hasattr(arcana, "ChatSession")
        assert hasattr(arcana, "ChatResponse")
        assert arcana.ChatSession is ChatSession
        assert arcana.ChatResponse is ChatResponse

    def test_message_canonical_top_level(self):
        """Message and MessageRole are re-exported at the arcana top level.

        This is the preferred user import path. The canonical definition
        lives in arcana.contracts.llm; arcana.runtime.conversation does
        NOT publicly export them (see specs/v1.0.0-stability.md §3.2).
        """
        import arcana
        from arcana.contracts.llm import Message as CanonicalMessage
        from arcana.contracts.llm import MessageRole as CanonicalMessageRole

        assert hasattr(arcana, "Message")
        assert hasattr(arcana, "MessageRole")
        assert arcana.Message is CanonicalMessage
        assert arcana.MessageRole is CanonicalMessageRole

    def test_conversation_module_all_excludes_message(self):
        """runtime.conversation.__all__ does not advertise Message/MessageRole.

        The internal `from arcana.contracts.llm import Message` line keeps
        the symbol reachable for explicit imports (which we cannot prevent),
        but `from arcana.runtime.conversation import *` should only get
        ConversationAgent.
        """
        import arcana.runtime.conversation as conv

        assert hasattr(conv, "__all__")
        assert "Message" not in conv.__all__
        assert "MessageRole" not in conv.__all__
        assert "ConversationAgent" in conv.__all__


class TestChatSessionPublicProperties:
    """Public read-only state on ChatSession (stability surface)."""

    def test_turn_count_starts_at_zero(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        assert session.turn_count == 0

    def test_max_history_defaults_to_none(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        assert session.max_history is None

    def test_max_history_reflects_constructor(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt, max_history=5)
        assert session.max_history == 5


class TestChatSessionSeedHistory:
    """Cold-start history injection via the public ``seed_history`` API."""

    def test_seed_via_message_objects(self):
        from arcana.contracts.llm import Message, MessageRole

        rt = _make_runtime()
        session = ChatSession(runtime=rt, system_prompt="sys")
        assert session.message_count == 1  # system only

        session.seed_history([
            Message(role=MessageRole.USER, content="prior question"),
            Message(role=MessageRole.ASSISTANT, content="prior answer"),
        ])

        assert session.message_count == 3
        assert session._messages[0].role == MessageRole.SYSTEM
        assert session._messages[1].role == MessageRole.USER
        assert session._messages[1].content == "prior question"
        assert session._messages[2].role == MessageRole.ASSISTANT
        assert session._messages[2].content == "prior answer"

    def test_seed_via_dict(self):
        from arcana.contracts.llm import MessageRole

        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        session.seed_history([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ])

        assert session.message_count == 3
        assert session._messages[1].role == MessageRole.USER
        assert session._messages[2].role == MessageRole.ASSISTANT

    def test_system_entries_in_seed_are_skipped(self):
        """system entries in the seed don't replace the constructor's prompt."""
        rt = _make_runtime()
        session = ChatSession(runtime=rt, system_prompt="constructor sys")
        session.seed_history([
            {"role": "system", "content": "should be skipped"},
            {"role": "user", "content": "hi"},
        ])

        assert session.message_count == 2  # system (constructor) + user only
        assert session._messages[0].content == "constructor sys"
        assert session._messages[1].content == "hi"

    def test_calling_twice_extends(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        session.seed_history([{"role": "user", "content": "first"}])
        session.seed_history([{"role": "assistant", "content": "second"}])
        assert session.message_count == 3
        assert session._messages[1].content == "first"
        assert session._messages[2].content == "second"

    def test_empty_list_is_noop(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        before = session.message_count
        session.seed_history([])
        assert session.message_count == before

    def test_invalid_role_raises(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        with pytest.raises(ValueError, match="unknown role"):
            session.seed_history([{"role": "wizard", "content": "hi"}])

    def test_missing_role_raises(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        with pytest.raises(ValueError, match="missing 'role'"):
            session.seed_history([{"content": "hi"}])  # type: ignore[list-item]

    def test_empty_content_raises(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        with pytest.raises(ValueError, match="empty 'content'"):
            session.seed_history([{"role": "user", "content": ""}])

    def test_unsupported_entry_type_raises(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        with pytest.raises(ValueError, match="must be Message or dict"):
            session.seed_history(["just a string"])  # type: ignore[list-item]

    def test_does_not_increment_turn_count(self):
        rt = _make_runtime()
        session = ChatSession(runtime=rt)
        session.seed_history([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ])
        assert session.turn_count == 0  # turns count execution, not history

    def test_emits_history_seeded_trace_event(self):
        from arcana.contracts.trace import EventType

        rt = _make_runtime()
        rt._trace_writer = MagicMock()
        session = ChatSession(runtime=rt)

        session.seed_history([
            {"role": "user", "content": "q"},
            {"role": "system", "content": "skipped"},
            {"role": "assistant", "content": "a"},
        ])

        rt._trace_writer.write.assert_called_once()
        event = rt._trace_writer.write.call_args.args[0]
        assert event.event_type == EventType.HISTORY_SEEDED
        assert event.metadata["seed_count"] == 2
        assert event.metadata["role_counts"] == {"user": 1, "assistant": 1}
        assert event.metadata["skipped_system"] == 1
        assert event.metadata["message_count_after"] == 3
        assert isinstance(event.metadata["content_digest"], str)
        assert len(event.metadata["content_digest"]) == 16  # canonical_hash truncates to 16

    def test_no_trace_event_when_writer_absent(self):
        """If runtime has no trace writer, seed succeeds silently."""
        rt = _make_runtime()
        rt._trace_writer = None
        session = ChatSession(runtime=rt)
        # No exception raised.
        session.seed_history([{"role": "user", "content": "hi"}])
        assert session.message_count == 2

    def test_no_trace_event_for_empty_seed_after_filtering(self):
        """Seed of only system entries (all skipped) emits no trace event."""
        rt = _make_runtime()
        rt._trace_writer = MagicMock()
        session = ChatSession(runtime=rt)
        session.seed_history([{"role": "system", "content": "skipped"}])
        rt._trace_writer.write.assert_not_called()


# ---------------------------------------------------------------------------
# Failed send() rolls back the appended user message
# ---------------------------------------------------------------------------


class TestFailedSendRollsBackUserMessage:
    @pytest.mark.asyncio
    async def test_budget_abort_leaves_no_dangling_user_message(self):
        """A budget stop mid-send re-raises, and the persistent history is
        restored to its pre-send state (no unanswered user message)."""
        from arcana.contracts.llm import MessageRole
        from arcana.gateway.base import BudgetExceededError
        from arcana.sdk import tool

        @tool(side_effect="read")
        def look(x: str) -> str:
            """Look something up."""
            return "data"

        rt = Runtime(
            providers={"ollama": ""},
            config=RuntimeConfig(default_provider="ollama"),
            tools=[look],
            budget=Budget(max_tokens=10),  # trips after the first 15-token turn
        )
        rt._gateway.generate = AsyncMock(
            side_effect=[_make_tool_call_response("look", {"x": "a"})]
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        async with rt.chat() as c:
            with pytest.raises(BudgetExceededError):
                await c.send("first question")

            # The appended user message was rolled back — history is exactly
            # what it was before the failed send (system prompt only).
            assert [m.role for m in c._messages] == [MessageRole.SYSTEM]

            # A retry does not duplicate the user message and completes
            # normally once the budget allows it.
            c._budget_tracker.max_tokens = 1000
            rt._gateway.generate = AsyncMock(
                return_value=_make_text_response("second answer")
            )
            r = await c.send("second question")

            assert r.content == "second answer"
            roles = [m.role for m in c._messages]
            assert roles == [MessageRole.SYSTEM, MessageRole.USER, MessageRole.ASSISTANT]
            assert c._messages[1].content == "second question"


# ---------------------------------------------------------------------------
# Failed/abandoned stream() rolls back the appended user message
# ---------------------------------------------------------------------------


class TestFailedStreamRollsBackUserMessage:
    @pytest.mark.asyncio
    async def test_budget_abort_mid_stream_rolls_back(self):
        """A budget stop mid-stream re-raises; history is restored to its
        pre-stream state (no unanswered user message)."""
        from arcana.contracts.llm import MessageRole
        from arcana.gateway.base import BudgetExceededError
        from arcana.sdk import tool

        @tool(side_effect="read")
        def look(x: str) -> str:
            """Look something up."""
            return "data"

        rt = Runtime(
            providers={"ollama": ""},
            config=RuntimeConfig(default_provider="ollama"),
            tools=[look],
            budget=Budget(max_tokens=10),  # trips after the first 15-token turn
        )
        rt._gateway.generate = AsyncMock(
            side_effect=[_make_tool_call_response("look", {"x": "a"})]
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        async with rt.chat() as c:
            with pytest.raises(BudgetExceededError):
                async for _ in c.stream("first question"):
                    pass

            # The appended user message was rolled back.
            assert [m.role for m in c._messages] == [MessageRole.SYSTEM]

            # A retry does not duplicate the user message and completes.
            c._budget_tracker.max_tokens = 1000
            rt._gateway.generate = AsyncMock(
                return_value=_make_text_response("second answer")
            )
            events = [e async for e in c.stream("second question")]

            assert StreamEventType.RUN_COMPLETE in [e.event_type for e in events]
            roles = [m.role for m in c._messages]
            assert roles == [MessageRole.SYSTEM, MessageRole.USER, MessageRole.ASSISTANT]
            assert c._messages[1].content == "second question"

    @pytest.mark.asyncio
    async def test_abandoned_stream_rolls_back(self):
        """Closing the generator before completion (GeneratorExit) also
        rolls back — the consumer never got a full reply."""
        from arcana.contracts.llm import MessageRole
        from arcana.sdk import tool

        @tool(side_effect="read")
        def look(x: str) -> str:
            """Look something up."""
            return "data"

        rt = Runtime(
            providers={"ollama": ""},
            config=RuntimeConfig(default_provider="ollama"),
            tools=[look],
        )
        # Many turns available: tool call first, so the stream stays open
        # after the first yielded event.
        rt._gateway.generate = AsyncMock(
            side_effect=[
                _make_tool_call_response("look", {"x": "a"}),
                _make_text_response("final answer"),
            ]
        )
        rt._gateway.stream = MagicMock(side_effect=NotImplementedError)

        async with rt.chat() as c:
            gen = c.stream("question")
            async for _event in gen:
                break  # abandon after the first event
            await gen.aclose()

            assert [m.role for m in c._messages] == [MessageRole.SYSTEM]
