"""Eval — evaluation harness for agent testing and regression gating."""

from arcana.contracts.eval import (
    EvalCase,
    EvalReport,
    EvalResult,
    GateConfig,
    OutcomeCriterion,
    RegressionResult,
)
from arcana.eval.evolution import (
    DEFAULT_EVOLUTION_GATE_CONFIG,
    EvolutionReview,
    build_evidence_bundle_from_traces,
    create_proposal,
    evaluate_proposal,
    render_review_markdown,
    write_proposal_artifact,
)
from arcana.eval.gate import (
    DifferentialGateConfig,
    DifferentialGateResult,
    DifferentialMetrics,
    RegressionGate,
    detect_silent_exception_swallowing,
)
from arcana.eval.llm_judge import CriterionScore, JudgeResult, LLMJudge
from arcana.eval.proposer import (
    OfflineSkillProposer,
    ProposalGenerationResult,
    SkillImprovementDraft,
    extract_failure_digest,
)
from arcana.eval.runner import EvalRunner

__all__ = [
    # Contracts
    "EvalCase",
    "EvalReport",
    "EvalResult",
    "GateConfig",
    "OutcomeCriterion",
    "RegressionResult",
    # Core
    "DifferentialGateConfig",
    "DifferentialGateResult",
    "DifferentialMetrics",
    "EvalRunner",
    "RegressionGate",
    "detect_silent_exception_swallowing",
    # Offline Evolution Pipeline (Constitution v3.7)
    "DEFAULT_EVOLUTION_GATE_CONFIG",
    "EvolutionReview",
    "OfflineSkillProposer",
    "ProposalGenerationResult",
    "SkillImprovementDraft",
    "build_evidence_bundle_from_traces",
    "create_proposal",
    "evaluate_proposal",
    "extract_failure_digest",
    "render_review_markdown",
    "write_proposal_artifact",
    # LLM Judge
    "CriterionScore",
    "JudgeResult",
    "LLMJudge",
]
