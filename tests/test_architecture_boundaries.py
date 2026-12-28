"""Static AST architecture boundary guards (PR 1.1).

Pins the four directional dependency redlines from
``specs/architecture-convergence-plan.md`` §4 so reverse/circular imports
cannot quietly creep back in via lazy function-local imports:

1. ``utils/`` has zero internal Arcana dependencies (may only import
   ``arcana.utils.*``). ``contracts/`` never imports upper layers at runtime
   (``context``, ``runtime``, ``gateway``, ``tool_gateway``, ``runtime_core``,
   ``_session``, ``_chat_session``, ``_config``, ``_content``, ``sdk``,
   ``eval``, ``cli``, ``mcp``, ``graph``, ``memory``, ``rag``,
   ``multi_agent``, ``experimental``).
2. ``runtime/`` and ``tool_gateway/`` never import ``runtime_core``,
   ``_session``, ``_chat_session``, or ``sdk`` at runtime.
3. ``runtime_core``, ``_session``, ``_chat_session``, ``_config``, and
   ``_content`` never import ``sdk`` at runtime; ``_session``,
   ``_chat_session``, ``_config``, and ``_content`` never import
   ``runtime_core`` at runtime; ``_config`` and ``_content`` may only import
   L0 (``arcana.utils.*`` / ``arcana.contracts.*``).
4. ``runtime/`` never imports ``eval/`` (neither runtime nor ``TYPE_CHECKING``).
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "arcana"


def _is_type_checking_expr(test: ast.expr) -> bool:
    """Return True if ``test`` is ``TYPE_CHECKING`` or ``<mod>.TYPE_CHECKING``."""
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _is_not_type_checking_expr(test: ast.expr) -> bool:
    """Return True if ``test`` is ``not TYPE_CHECKING`` or ``not <mod>.TYPE_CHECKING``."""
    return isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and _is_type_checking_expr(test.operand)


def _package_parts_for_rel_path(rel_path: Path) -> list[str]:
    """Return the package path segments for ``rel_path`` under ``src/arcana/``.

    For example:
    - ``_session.py`` -> ``["arcana"]``
    - ``runtime/conversation.py`` -> ``["arcana", "runtime"]``
    - ``runtime/__init__.py`` -> ``["arcana", "runtime"]``
    """
    parts = list(rel_path.parts)
    if parts[-1] == "__init__.py":
        return ["arcana", *parts[:-1]]
    return ["arcana", *parts[:-1]]


def _collect_arcana_imports_from_source(
    source: str,
    rel_path: Path,
    *,
    include_type_checking: bool = False,
) -> list[tuple[int, str]]:
    """Return ``(lineno, top_target)`` pairs for all ``arcana.<target>`` imports.

    Handles both absolute imports AND relative imports (``from ..sdk import ...``)
    and inspects ONLY the runtime branch of ``if TYPE_CHECKING: ... else: ...``
    blocks when ``include_type_checking=False``.
    """
    tree = ast.parse(source, filename=str(rel_path))
    package_parts = _package_parts_for_rel_path(rel_path)
    found: list[tuple[int, str]] = []

    def _record_import_from(node: ast.ImportFrom) -> None:
        lineno = node.lineno
        if node.level and node.level > 0:
            up = node.level - 1
            if up > len(package_parts):
                return
            base_parts = package_parts[: len(package_parts) - up] if up > 0 else list(package_parts)
            mod_parts = base_parts + (node.module.split(".") if node.module else [])
            if not mod_parts or mod_parts[0] != "arcana":
                return
            if len(mod_parts) >= 2:
                found.append((lineno, mod_parts[1]))
            else:
                for alias in node.names:
                    if alias.name != "*":
                        found.append((lineno, alias.name))
            return

        if node.module == "arcana":
            for alias in node.names:
                if alias.name != "*":
                    found.append((lineno, alias.name))
        elif node.module and node.module.startswith("arcana."):
            parts = node.module.split(".")
            found.append((lineno, parts[1]))

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and not include_type_checking:
            if _is_type_checking_expr(node.test):
                # Skip TYPE_CHECKING-only body, but STILL inspect runtime `else:` branch.
                for stmt in node.orelse:
                    _visit(stmt)
                return
            if _is_not_type_checking_expr(node.test):
                # `if not TYPE_CHECKING:` body runs at runtime; `else:` is type-checking only.
                for stmt in node.body:
                    _visit(stmt)
                return

        if isinstance(node, ast.ImportFrom):
            _record_import_from(node)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("arcana."):
                    parts = alias.name.split(".")
                    found.append((node.lineno, parts[1]))

        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return found


def _collect_arcana_imports(
    file_path: Path,
    *,
    include_type_checking: bool = False,
) -> list[tuple[int, str]]:
    """Return ``(lineno, top_target)`` pairs for all ``arcana.<target>`` imports."""
    source = file_path.read_text(encoding="utf-8")
    rel_path = file_path.relative_to(SRC_ROOT)
    return _collect_arcana_imports_from_source(
        source,
        rel_path,
        include_type_checking=include_type_checking,
    )


def _iter_py_files(rel_dir: str) -> list[Path]:
    return sorted((SRC_ROOT / rel_dir).rglob("*.py"))


def _format_violations(violations: list[str]) -> str:
    return "Architecture boundary violations found:\n" + "\n".join(
        f"  - {v}" for v in violations
    )


def test_utils_has_zero_internal_arcana_dependencies() -> None:
    """Redline 1a: ``arcana.utils`` is L0 leaf — may only import ``arcana.utils``."""
    violations: list[str] = []
    for path in _iter_py_files("utils"):
        rel = path.relative_to(SRC_ROOT)
        for lineno, target in _collect_arcana_imports(path, include_type_checking=True):
            if target != "utils":
                violations.append(f"{rel}:{lineno} imports arcana.{target}")
    assert not violations, _format_violations(violations)


def test_contracts_never_imports_upper_layers_at_runtime() -> None:
    """Redline 1b: ``arcana.contracts`` may only import L0 (contracts/utils) at runtime."""
    allowed = {"contracts", "utils"}
    violations: list[str] = []
    for path in _iter_py_files("contracts"):
        rel = path.relative_to(SRC_ROOT)
        for lineno, target in _collect_arcana_imports(path, include_type_checking=False):
            if target not in allowed:
                violations.append(f"{rel}:{lineno} imports arcana.{target} at runtime")
    assert not violations, _format_violations(violations)


def test_runtime_and_tool_gateway_never_reverse_import_facade_or_sdk() -> None:
    """Redline 2: ``runtime/`` and ``tool_gateway/`` must not import facade/sdk."""
    forbidden = {"runtime_core", "_session", "_chat_session", "sdk"}
    violations: list[str] = []
    for pkg in ("runtime", "tool_gateway"):
        for path in _iter_py_files(pkg):
            rel = path.relative_to(SRC_ROOT)
            for lineno, target in _collect_arcana_imports(
                path, include_type_checking=False
            ):
                if target in forbidden:
                    violations.append(
                        f"{rel}:{lineno} reverse-imports arcana.{target}"
                    )
    assert not violations, _format_violations(violations)


def test_facade_and_internal_session_modules_obey_layering() -> None:
    """Redline 3: facade & extracted internal modules never reverse-import sdk/runtime_core."""
    violations: list[str] = []

    # None of these may import sdk at runtime (including ALL top-level internal _*.py modules).
    top_level_internals = tuple(
        sorted(p.name for p in SRC_ROOT.glob("_*.py") if p.name != "__init__.py")
    )
    no_sdk_files = ("runtime_core.py", *top_level_internals)
    for fname in no_sdk_files:
        path = SRC_ROOT / fname
        for lineno, target in _collect_arcana_imports(path, include_type_checking=False):
            if target == "sdk":
                violations.append(f"{fname}:{lineno} reverse-imports arcana.sdk")

    # Extracted internal modules must never reverse-import runtime_core at runtime.
    for fname in top_level_internals:
        path = SRC_ROOT / fname
        for lineno, target in _collect_arcana_imports(path, include_type_checking=False):
            if target == "runtime_core":
                violations.append(
                    f"{fname}:{lineno} reverse-imports arcana.runtime_core"
                )

    # _config.py and _content.py are L0-adjacent helpers: only utils/contracts allowed
    # (even under TYPE_CHECKING).
    l0_allowed = {"utils", "contracts"}
    for fname in ("_config.py", "_content.py"):
        path = SRC_ROOT / fname
        for lineno, target in _collect_arcana_imports(path, include_type_checking=True):
            if target not in l0_allowed:
                violations.append(
                    f"{fname}:{lineno} imports non-L0 arcana.{target}"
                )

    assert not violations, _format_violations(violations)


def test_runtime_never_imports_eval() -> None:
    """Redline 4: ``arcana.runtime`` is physically isolated from ``arcana.eval``."""
    violations: list[str] = []
    for path in _iter_py_files("runtime"):
        rel = path.relative_to(SRC_ROOT)
        for lineno, target in _collect_arcana_imports(path, include_type_checking=True):
            if target == "eval":
                violations.append(f"{rel}:{lineno} imports arcana.eval")
    assert not violations, _format_violations(violations)


def test_empty_streaming_shell_removed() -> None:
    """Empty shell directory ``src/arcana/streaming`` should stay deleted."""
    assert not (SRC_ROOT / "streaming").exists()


def test_conversation_agent_instantiated_only_in_factory() -> None:
    """PR 1.2 guard: production code must assemble ConversationAgent via _agent_factory."""
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT)
        # Allow the factory itself and eval/ CI baseline harness.
        if rel == Path("_agent_factory.py") or rel.parts[0] == "eval":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Name) and func.id == "ConversationAgent"
                ) or (
                    isinstance(func, ast.Attribute)
                    and func.attr == "ConversationAgent"
                ):
                    violations.append(
                        f"{rel}:{node.lineno} instantiates ConversationAgent directly"
                    )
    assert not violations, _format_violations(violations)


def test_backward_compatible_reexports_preserved() -> None:
    """Re-exported symbols resolve to the exact canonical objects (zero API break)."""
    import arcana
    from arcana import _config, _content, runtime_core, sdk
    from arcana.context import builder
    from arcana.tool_gateway import function_tool
    from arcana.utils import text, tokens

    assert builder.estimate_tokens is tokens.estimate_tokens
    assert builder._content_text is tokens._content_text
    assert runtime_core.strip_code_fences is text.strip_code_fences
    assert runtime_core.Budget is _config.Budget
    assert runtime_core.RuntimeConfig is _config.RuntimeConfig
    assert runtime_core.ChainStep is _config.ChainStep
    assert runtime_core.ChainResult is _config.ChainResult
    assert runtime_core.BatchResult is _config.BatchResult
    assert runtime_core.AgentConfig is _config.AgentConfig
    assert arcana.Budget is _config.Budget
    assert arcana.RuntimeConfig is _config.RuntimeConfig
    assert sdk.build_content_blocks is _content.build_content_blocks
    assert sdk._FunctionToolProvider is function_tool._FunctionToolProvider


def test_ast_guard_catches_relative_imports_and_type_checking_else_branches() -> None:
    """Self-test for the AST guard: relative imports and TYPE_CHECKING else branches."""
    src = """\
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from arcana.sdk import run
    from ..sdk import Tool
else:
    from arcana.runtime_core import Runtime
    from .. import sdk
    from ..sdk import tool

if not TYPE_CHECKING:
    from .._session import Session
else:
    from arcana.eval import EvalGate
"""
    rel_path = Path("runtime/conversation.py")

    runtime_targets = {
        target
        for _, target in _collect_arcana_imports_from_source(
            src, rel_path, include_type_checking=False
        )
    }
    # Must catch runtime `else:` of `if TYPE_CHECKING:` (both absolute and relative)
    # and runtime `body` of `if not TYPE_CHECKING:`, while skipping type-only imports.
    assert runtime_targets == {"runtime_core", "sdk", "_session"}

    all_targets = {
        target
        for _, target in _collect_arcana_imports_from_source(
            src, rel_path, include_type_checking=True
        )
    }
    assert all_targets == {"runtime_core", "sdk", "_session", "eval"}


def test_no_source_module_exceeds_line_ceiling() -> None:
    """Whole-repo decomposition guard: no module under ``src/arcana/`` may exceed 1,150 lines."""
    max_lines = 1150
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        if line_count > max_lines:
            rel = path.relative_to(SRC_ROOT)
            violations.append(f"{rel}: {line_count} lines (limit {max_lines})")
    assert not violations, _format_violations(violations)


def test_checkpoint_helper_has_zero_private_agent_attribute_accesses() -> None:
    """Phase 4 guard: ``_conversation_checkpoint.py`` communicates only via host methods."""
    ckpt_path = SRC_ROOT / "runtime" / "_conversation_checkpoint.py"
    tree = ast.parse(ckpt_path.read_text(encoding="utf-8"), filename=str(ckpt_path))
    violations: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "agent"
            and node.attr.startswith("_")
        ):
            violations.append(f"_conversation_checkpoint.py:{node.lineno} accesses agent.{node.attr}")
    assert not violations, _format_violations(violations)
