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


def _collect_arcana_imports(
    file_path: Path,
    *,
    include_type_checking: bool = False,
) -> list[tuple[int, str]]:
    """Return ``(lineno, top_target)`` pairs for all ``arcana.<target>`` imports."""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))

    type_checking_lines: set[int] = set()
    if not include_type_checking:
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                test_src = ast.unparse(node.test)
                if "TYPE_CHECKING" in test_src:
                    for sub in ast.walk(node):
                        if hasattr(sub, "lineno"):
                            type_checking_lines.add(sub.lineno)

    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        if not include_type_checking and lineno in type_checking_lines:
            continue

        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "arcana":
                for alias in node.names:
                    found.append((lineno, alias.name))
            elif node.module.startswith("arcana."):
                parts = node.module.split(".")
                found.append((lineno, parts[1]))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("arcana."):
                    parts = alias.name.split(".")
                    found.append((lineno, parts[1]))

    return found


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

    # None of these may import sdk at runtime.
    no_sdk_files = (
        "runtime_core.py",
        "_session.py",
        "_chat_session.py",
        "_agent_factory.py",
        "_config.py",
        "_content.py",
    )
    for fname in no_sdk_files:
        path = SRC_ROOT / fname
        for lineno, target in _collect_arcana_imports(path, include_type_checking=False):
            if target == "sdk":
                violations.append(f"{fname}:{lineno} reverse-imports arcana.sdk")

    # Extracted internal modules must never reverse-import runtime_core at runtime.
    no_runtime_core_files = (
        "_session.py",
        "_chat_session.py",
        "_agent_factory.py",
        "_config.py",
        "_content.py",
    )
    for fname in no_runtime_core_files:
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
