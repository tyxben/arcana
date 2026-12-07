"""Arcana Agent Platform - A controllable, reproducible, and evaluable Agent Platform."""

from typing import TYPE_CHECKING, Any

__version__ = "1.4.0"

from arcana.contracts.context import ContextReport as ContextReport
from arcana.contracts.context import ContextStrategy as ContextStrategy
from arcana.contracts.llm import Message as Message
from arcana.contracts.llm import MessageRole as MessageRole
from arcana.contracts.mcp import MCPServerConfig as MCPServerConfig
from arcana.contracts.streaming import StreamEvent as StreamEvent
from arcana.contracts.streaming import StreamEventType as StreamEventType
from arcana.multi_agent.agent_pool import AgentPool as AgentPool
from arcana.runtime_core import AgentConfig as AgentConfig
from arcana.runtime_core import BatchResult as BatchResult
from arcana.runtime_core import Budget as Budget
from arcana.runtime_core import BudgetScope as BudgetScope
from arcana.runtime_core import ChainResult as ChainResult
from arcana.runtime_core import ChainStep as ChainStep
from arcana.runtime_core import ChatResponse as ChatResponse
from arcana.runtime_core import ChatSession as ChatSession
from arcana.runtime_core import EventCallback as EventCallback
from arcana.runtime_core import RunResult as RuntimeResult  # noqa: F401
from arcana.runtime_core import Runtime as Runtime
from arcana.runtime_core import RuntimeConfig as RuntimeConfig
from arcana.runtime_core import Session as Session
from arcana.sdk import RunResult as RunResult
from arcana.sdk import Tool as Tool
from arcana.sdk import run as run
from arcana.sdk import tool as tool

if TYPE_CHECKING:
    from arcana.graph import END as END
    from arcana.graph import START as START
    from arcana.graph import StateGraph as StateGraph

_DEPRECATED_GRAPH_EXPORTS = frozenset({"StateGraph", "START", "END"})


def __getattr__(name: str) -> Any:
    if name in _DEPRECATED_GRAPH_EXPORTS:
        import warnings

        warnings.warn(
            f"arcana.{name} (arcana.graph) is deprecated as of v1.4.0 and will be "
            "extracted to the standalone 'arcana-graph' package in v2.0.0. "
            "Migrate to 'arcana-graph', Runtime.chain(), or plain Python control flow. "
            "See CHANGELOG.md for migration recipes.",
            DeprecationWarning,
            stacklevel=2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from arcana import graph as _graph

        return getattr(_graph, name)
    raise AttributeError(f"module 'arcana' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _DEPRECATED_GRAPH_EXPORTS)
