"""Verifier Agent — hallucination mitigation: claim-to-source matching + confidence gating."""

from __future__ import annotations

from pydantic import BaseModel, Field

from config.settings import get_settings
from config.utils import TimedStep, append_audit, estimate_cost, get_llm, structured_invoke
from schemas.state import AgentTrace, Claim, GraphState, VerificationResult


class ClaimCheck(BaseModel):
    claim_id: str
    supported: bool
    matching_chunk_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class VerifierOutput(BaseModel):
    checks: list[ClaimCheck] = Field(default_factory=list)
    overall_notes: str = ""


def _has_valid_citation(claim: Claim, chunk_ids: set[str]) -> bool:
    """Hard rule helpers before LLM adjudication."""
    if not claim.citation_ids:
        return False
    return any(cid in chunk_ids for cid in claim.citation_ids)


def verifier_node(state: GraphState) -> dict:
    settings = get_settings()
    with TimedStep("verifier") as timer:
        if not state.findings:
            return {
                "verifications": [],
                "traces": [
                    AgentTrace(
                        step="verifier",
                        status="skipped",
                        detail="no_findings",
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }

        chunk_ids = {c.chunk_id for c in state.citations}
        excerpts = {c.chunk_id: c.excerpt for c in state.citations}
        costs = []
        verifications: list[VerificationResult] = []
        updated_findings = []

        try:
            llm = get_llm("strong")  # strong model for adjudication
            for finding in state.findings:
                # Layer 1+4: deterministic claim filtering before LLM verification
                surviving_claims: list[Claim] = []
                unsupported: list[str] = []
                for claim in finding.claims:
                    if claim.citation_ids and not _has_valid_citation(claim, chunk_ids):
                        unsupported.append(claim.claim_id)
                        claim.verified = False
                        claim.verification_notes = "invalid citation ids"
                        continue

                    if not claim.citation_ids and not claim.numeric:
                        unsupported.append(claim.claim_id)
                        claim.verified = False
                        claim.verification_notes = "claim missing citation"
                        continue

                    surviving_claims.append(claim)

                if not surviving_claims and not finding.quant_signal_ids:
                    finding.claims = []
                    finding.confidence = 0.0
                    updated_findings.append(finding)
                    verifications.append(
                        VerificationResult(
                            finding_id=finding.finding_id,
                            approved=False,
                            confidence_adjusted=0.0,
                            unsupported_claims=unsupported,
                            notes="no grounded claims or quant signals",
                        )
                    )
                    continue

                cite_block = "\n".join(
                    f"[{cid}] {excerpts[cid][:400]}" for cid in chunk_ids if cid in excerpts
                )
                claims_block = "\n".join(
                    f"- id={c.claim_id} citations={c.citation_ids} text={c.text}"
                    for c in surviving_claims
                ) or "(no claims)"

                prompt = f"""You are an independent verifier. For each claim, check whether the
cited source chunks actually support it. Be strict.

Finding summary: {finding.summary}
Category: {finding.category}
Claims:
{claims_block}

Source chunks:
{cite_block}
"""
                out = structured_invoke(llm, VerifierOutput, prompt)
                c = estimate_cost(settings.strong_model, len(prompt) // 4, 300)
                c.step = f"verifier:{finding.finding_id[:8]}"
                costs.append(c)

                check_map = {ch.claim_id: ch for ch in out.checks}
                final_claims: list[Claim] = []
                for claim in surviving_claims:
                    ch = check_map.get(claim.claim_id)
                    if ch is None:
                        # If verifier omitted, keep only if citations present
                        claim.verified = bool(claim.citation_ids) or not claim.numeric
                    else:
                        claim.verified = ch.supported
                        claim.verification_notes = ch.reason
                        if not ch.supported:
                            unsupported.append(claim.claim_id)
                    if claim.verified:
                        final_claims.append(claim)

                # Confidence gating adjustment
                support_ratio = (
                    len(final_claims) / max(len(finding.claims), 1) if finding.claims else 1.0
                )
                adjusted = round(finding.confidence * (0.5 + 0.5 * support_ratio), 3)
                approved = (
                    adjusted >= settings.human_review_threshold
                    and len(unsupported) == 0
                    and (final_claims or finding.quant_signal_ids)
                )

                finding.claims = final_claims
                finding.confidence = adjusted
                updated_findings.append(finding)

                verifications.append(
                    VerificationResult(
                        finding_id=finding.finding_id,
                        approved=approved,
                        confidence_adjusted=adjusted,
                        unsupported_claims=unsupported,
                        notes=out.overall_notes,
                    )
                )

            append_audit(
                {
                    "agent": "verifier",
                    "run_id": state.run_id,
                    "ticker": state.event.ticker,
                    "approved": sum(1 for v in verifications if v.approved),
                    "total": len(verifications),
                    "unsupported_claims": sum(len(v.unsupported_claims) for v in verifications),
                }
            )

            return {
                "findings": updated_findings,
                "verifications": verifications,
                "costs": costs,
                "traces": [
                    AgentTrace(
                        step="verifier",
                        status="ok",
                        detail=f"approved={sum(1 for v in verifications if v.approved)}/{len(verifications)}",
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
        except Exception as e:  # noqa: BLE001
            return {
                "errors": [f"verifier: {e}"],
                "traces": [
                    AgentTrace(
                        step="verifier",
                        status="error",
                        detail=str(e),
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
