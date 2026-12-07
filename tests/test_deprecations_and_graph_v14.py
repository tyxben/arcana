"""Tests for Step 2C: LLMNode budget/trace enforcement and v1.4.0 deprecations."""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from arcana.contracts.llm import LLMRequest, LLMResponse, ModelConfig, TokenUsage
from arcana.contracts.trace import AgentRole, EventType, TraceContext, TraceEvent
from arcana.gateway.budget import BudgetExceededError, BudgetTracker


def _make_response(content: str = "ok", tokens: int = 50, cost: float = 0.01) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="mock-model",
        usage=TokenUsage(
            prompt_tokens=tokens // 2,
            completion_tokens=tokens - tokens // 2,
            total_tokens=tokens,
            cost_estimate=cost,
        ),
        finish_reason="stop",
    )


class TestLLMNodeBudgetAndTrace:
    """LLMNode must enforce BudgetTracker and forward TraceContext."""

    @pytest.mark.asyncio
    async def test_llm_node_enforces_budget_and_forwards_trace_ctx(self) -> None:
        from arcana.graph.nodes.llm_node import LLMNode

        captured: dict[str, Any] = {}

        class FakeGateway:
            async def generate(
                self,
                request: LLMRequest,
                config: ModelConfig,
                trace_ctx: TraceContext | None = None,
            ) -> LLMResponse:
                captured["request"] = request
                captured["config"] = config
                captured["trace_ctx"] = trace_ctx
                return _make_response(content="hello", tokens=60, cost=0.05)

        tracker = BudgetTracker(max_tokens=100, max_cost_usd=1.0)
        node = LLMNode(
            FakeGateway(),  # type: ignore[arg-type]
            model_config=ModelConfig(provider="mock", model_id="mock-m"),
            system_prompt="Be brief.",
            budget_tracker=tracker,
        )

        out = await node({"messages": [{"role": "user", "content": "hi"}], "run_id": "run-graph-1"})
        assert out["messages"][0]["content"] == "hello"
        assert isinstance(captured["trace_ctx"], TraceContext)
        assert captured["trace_ctx"].run_id == "run-graph-1"
        assert tracker.tokens_used == 60

        # Second call exceeds 100 token cap (60 + 60 = 120 > 100)
        with pytest.raises(BudgetExceededError):
            await node({"messages": [{"role": "user", "content": "again"}]})

    @pytest.mark.asyncio
    async def test_runtime_make_llm_node_wires_budget_and_warns(self) -> None:
        import arcana

        runtime = arcana.Runtime(providers={"deepseek": "sk-test"})
        fake_response = _make_response(content="answer", tokens=200, cost=0.5)
        runtime._gateway.generate = AsyncMock(return_value=fake_response)  # type: ignore[method-assign]

        with pytest.warns(DeprecationWarning, match="make_llm_node"):
            node = runtime.make_llm_node(
                system_prompt="sys",
                budget=arcana.Budget(max_tokens=100),
            )

        with pytest.raises(BudgetExceededError):
            await node({"messages": [{"role": "user", "content": "boom"}]})

        # Verify trace_ctx was passed to gateway.generate
        _, kwargs = runtime._gateway.generate.call_args
        assert isinstance(kwargs.get("trace_ctx"), TraceContext)

    @pytest.mark.asyncio
    async def test_llm_node_still_works_with_two_arg_mock(self) -> None:
        from arcana.graph.nodes.llm_node import LLMNode

        async def two_arg_generate(request: LLMRequest, config: ModelConfig) -> LLMResponse:
            return _make_response(content="two-arg-ok", tokens=10)

        gw = MagicMock()
        gw.generate = two_arg_generate

        node = LLMNode(gw)
        out = await node({"messages": [{"role": "user", "content": "hi"}]})
        assert out["messages"][0]["content"] == "two-arg-ok"


class TestTraceEventRoleDeprecation:
    """TraceEvent.role emits DeprecationWarning only for non-SYSTEM values."""

    def test_default_role_and_agent_name_emit_no_warning(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            ev1 = TraceEvent(run_id="r1", event_type=EventType.LLM_CALL)
            ev2 = TraceEvent(
                run_id="r2",
                event_type=EventType.LLM_CALL,
                agent_name="researcher",
            )
            ev3 = TraceEvent(
                run_id="r3",
                event_type=EventType.LLM_CALL,
                role=AgentRole.SYSTEM,
            )

        dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert dep_warnings == []
        assert ev1.role == AgentRole.SYSTEM
        assert ev2.agent_name == "researcher"
        assert ev3.role == AgentRole.SYSTEM

    def test_non_system_role_emits_deprecation_warning(self) -> None:
        with pytest.warns(DeprecationWarning, match="agent_name"):
            ev = TraceEvent(
                run_id="r-planner",
                event_type=EventType.LLM_CALL,
                role=AgentRole.PLANNER,
            )
        assert ev.role == AgentRole.PLANNER


class TestTopLevelImportCleanAndDeprecations:
    """Bare `import arcana` emits zero warnings; deprecated surfaces warn cleanly."""

    def test_bare_import_arcana_emits_zero_deprecation_warnings(self) -> None:
        # Run in a fresh subprocess so module-import warnings are accurately captured.
        repo_root = Path(__file__).resolve().parents[1]
        env_code = (
            "import warnings\n"
            "warnings.simplefilter('always', DeprecationWarning)\n"
            "with warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always', DeprecationWarning)\n"
            "    import arcana\n"
            "    deps = [str(w.message) for w in caught if w.category is DeprecationWarning]\n"
            "    assert deps == [], f'Unexpected warnings on import arcana: {deps}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", env_code],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    def test_top_level_graph_exports_warn_via_getattr(self) -> None:
        import arcana

        with pytest.warns(DeprecationWarning, match="arcana.START"):
            start = arcana.START
        assert start == "__start__"

        with pytest.warns(DeprecationWarning, match="arcana.END"):
            end = arcana.END
        assert end == "__end__"

        with pytest.warns(DeprecationWarning, match="arcana.StateGraph"):
            sg_cls = arcana.StateGraph

        with pytest.warns(DeprecationWarning, match="StateGraph"):
            sg_cls()

    def test_runtime_graph_and_tool_node_and_reducers_warn(self, tmp_path: Path) -> None:
        import arcana
        from arcana.graph.checkpointer import GraphCheckpointer
        from arcana.graph.reducers import append_reducer

        @arcana.tool()
        def ping() -> str:
            return "pong"

        runtime = arcana.Runtime(providers={"deepseek": "sk-test"}, tools=[ping])

        with pytest.warns(DeprecationWarning, match=r"Runtime\.graph"):
            runtime.graph()

        with pytest.warns(DeprecationWarning, match=r"Runtime\.make_tool_node"):
            runtime.make_tool_node()

        with pytest.warns(DeprecationWarning, match="append_reducer"):
            assert append_reducer([1], 2) == [1, 2]

        with pytest.warns(DeprecationWarning, match="GraphCheckpointer"):
            GraphCheckpointer(tmp_path / "gckpt")

    def test_v1_runtime_config_and_hooks_warn(self) -> None:
        from arcana.contracts.runtime import RuntimeConfig as V1RuntimeConfig
        from arcana.observability.hooks import BudgetWarningHook, MetricsHook

        with pytest.warns(DeprecationWarning, match=r"arcana\.RuntimeConfig"):
            V1RuntimeConfig()

        with pytest.warns(DeprecationWarning, match="MetricsHook"):
            MetricsHook()

        with pytest.warns(DeprecationWarning, match="BudgetWarningHook"):
            BudgetWarningHook()

    def test_legacy_memory_submodules_warn_while_run_memory_stays_silent(
        self, tmp_path: Path
    ) -> None:
        from arcana.contracts.memory import MemoryConfig
        from arcana.memory.episodic import EpisodicMemoryStore
        from arcana.memory.governance import WritePolicy
        from arcana.memory.long_term import LongTermMemoryStore
        from arcana.memory.manager import MemoryManager
        from arcana.memory.run_memory import RunMemoryStore
        from arcana.memory.working import WorkingMemoryStore
        from arcana.storage.memory import InMemoryBackend, InMemoryVectorStore

        # RunMemoryStore must NOT emit deprecation warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            RunMemoryStore()
        assert [w for w in caught if w.category is DeprecationWarning] == []

        backend = InMemoryBackend()
        vstore = InMemoryVectorStore()

        with pytest.warns(DeprecationWarning, match="EpisodicMemoryStore"):
            ep = EpisodicMemoryStore(backend=backend)

        with pytest.warns(DeprecationWarning, match="WorkingMemoryStore"):
            wk = WorkingMemoryStore(backend=backend, config=MemoryConfig())

        with pytest.warns(DeprecationWarning, match="MockEmbedder"):
            from arcana.rag.embedder import MockEmbedder

            emb = MockEmbedder()

        with pytest.warns(DeprecationWarning, match="LongTermMemoryStore"):
            ltm = LongTermMemoryStore(vector_store=vstore, embedder=emb, backend=backend)

        with pytest.warns(DeprecationWarning, match="MemoryManager"):
            MemoryManager(working=wk, long_term=ltm, episodic=ep, governance=WritePolicy())

    def test_experimental_rag_and_subagents_warn(self) -> None:
        import arcana
        from arcana.experimental.subagents import SubagentService
        from arcana.rag.chunker import Chunker
        from arcana.rag.embedder import MockEmbedder, OpenAIEmbedder
        from arcana.rag.reranker import BM25Reranker
        from arcana.rag.retriever import Retriever
        from arcana.rag.verifier import CitationVerifier
        from arcana.storage.memory import InMemoryVectorStore

        with pytest.warns(DeprecationWarning, match="Chunker"):
            Chunker()
        with pytest.warns(DeprecationWarning, match="BM25Reranker"):
            BM25Reranker()
        with pytest.warns(DeprecationWarning, match="CitationVerifier"):
            CitationVerifier()
        with pytest.warns(DeprecationWarning, match="OpenAIEmbedder"):
            OpenAIEmbedder(api_key="sk-test")
        with pytest.warns(DeprecationWarning, match="MockEmbedder"):
            emb = MockEmbedder()
        with pytest.warns(DeprecationWarning, match="Retriever"):
            Retriever(vector_store=InMemoryVectorStore(), embedder=emb)

        runtime = arcana.Runtime(providers={"deepseek": "sk-test"})
        with pytest.warns(DeprecationWarning, match="SubagentService"):
            SubagentService(runtime)
