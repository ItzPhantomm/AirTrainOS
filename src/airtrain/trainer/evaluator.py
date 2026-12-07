"""Hybrid benchmark evaluation harness for AirTrain behavioral capsules."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from airtrain.compiler.context_compiler import ContextCompiler, estimate_tokens
from airtrain.db.store import AirTrainStore
from airtrain.trainer.llm_driver import LLMDriver


@dataclass
class CaseResult:
    case_id: int
    suite: str
    is_anchor: bool
    passed: bool
    score: float
    tokens_compiled: int
    reason: str


@dataclass
class EvalSuiteReport:
    model_family: str
    capsule_version: int
    target_score: float
    anchor_score: float
    avg_tokens: float
    total_cases: int
    results: list[CaseResult] = field(default_factory=list)


class EvalHarness:
    """Evaluates behavioral policy capsules on anchor and task-specific suites."""

    def __init__(
        self,
        store: AirTrainStore,
        compiler: ContextCompiler | None = None,
        driver: LLMDriver | None = None,
    ) -> None:
        self.store = store
        self.compiler = compiler or ContextCompiler(store)
        self.driver = driver or LLMDriver(store)

    def load_cases(self, model_family: str, only_anchors: bool | None = None) -> list[dict[str, Any]]:
        clauses = ["(model_family = ? OR model_family = 'all')"]
        params: list[Any] = [model_family]
        if only_anchors is True:
            clauses.append("is_anchor = 1")
        elif only_anchors is False:
            clauses.append("is_anchor = 0")
        with self.store.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM eval_cases WHERE {' AND '.join(clauses)} ORDER BY id ASC",
                params,
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["validator_payload"] = json.loads(d.pop("validator_payload_json", "{}"))
                d["is_anchor"] = bool(d["is_anchor"])
                out.append(d)
            return out

    async def evaluate_capsule(
        self,
        model_family: str,
        capsule: dict[str, Any],
    ) -> EvalSuiteReport:
        cases = self.load_cases(model_family)
        results: list[CaseResult] = []
        total_tokens = 0

        for case in cases:
            compiled = await self.compiler.compile(
                query=f"{case['prompt']} {case['context_hints']}".strip(),
                model_name=model_family,
                provider_hint=model_family,
                capsule_override=capsule,
            )
            system_text = compiled.text
            total_tokens += estimate_tokens(system_text)
            resp = await self.driver.complete(
                prompt=case["prompt"],
                system=system_text,
                model_family=model_family,
            )
            score, reason = await self._score_output(case, resp.text)
            results.append(
                CaseResult(
                    case_id=case["id"],
                    suite=case["suite"],
                    is_anchor=case["is_anchor"],
                    passed=score >= 0.75,
                    score=score,
                    tokens_compiled=compiled.token_estimate,
                    reason=reason,
                )
            )

        target_scores = [r.score for r in results if not r.is_anchor]
        anchor_scores = [r.score for r in results if r.is_anchor]
        target_avg = sum(target_scores) / len(target_scores) if target_scores else (
            sum(r.score for r in results) / len(results) if results else 1.0
        )
        anchor_avg = sum(anchor_scores) / len(anchor_scores) if anchor_scores else 1.0
        avg_tokens = total_tokens / len(results) if results else 0.0

        return EvalSuiteReport(
            model_family=model_family,
            capsule_version=int(capsule.get("version", 1)),
            target_score=round(target_avg, 4),
            anchor_score=round(anchor_avg, 4),
            avg_tokens=round(avg_tokens, 2),
            total_cases=len(results),
            results=results,
        )

    async def _score_output(self, case: dict[str, Any], output: str) -> tuple[float, str]:
        vtype = case["validator_type"]
        payload = case["validator_payload"]
        text = output.strip()

        if vtype == "contains_all":
            req = payload.get("required", [])
            cs = bool(payload.get("case_sensitive", False))
            hay = text if cs else text.lower()
            if not req:
                return 1.0, "no required tokens"
            hits = sum(1 for item in req if (item if cs else str(item).lower()) in hay)
            score = hits / len(req)
            return score, f"matched {hits}/{len(req)} required keywords"

        if vtype == "regex":
            pat = payload.get("pattern", "")
            ok = bool(re.search(pat, text, re.MULTILINE | re.DOTALL))
            return (1.0 if ok else 0.0), ("regex matched" if ok else f"regex failed: {pat}")

        if vtype == "json_schema":
            cleaned = text
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                cleaned = m.group(0)
            try:
                obj = json.loads(cleaned)
            except Exception as exc:
                return 0.0, f"invalid JSON: {exc}"
            if not isinstance(obj, dict):
                return 0.0, "JSON output is not an object"
            req_keys = payload.get("required_keys", [])
            if not req_keys:
                return 1.0, "valid JSON"
            present = sum(1 for k in req_keys if k in obj)
            return present / len(req_keys), f"JSON keys {present}/{len(req_keys)}"

        if vtype == "llm_rubric":
            judge_prompt = (
                f"Score the candidate output from 0.0 to 1.0 against the rubric.\n"
                f"Rubric: {case['expected_rubric']}\n"
                f"Output:\n{text[:2000]}\n"
                f'Return JSON: {{"score": 0.0, "reason": "..."}}'
            )
            judge_resp = await self.driver.complete(prompt=judge_prompt, system="Strict evaluator returning JSON only.")
            m = re.search(r"\{.*\}", judge_resp.text, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    return max(0.0, min(1.0, float(parsed.get("score", 0.5)))), str(parsed.get("reason", "llm judged"))
                except Exception:
                    pass
            return 0.6, "rubric fallback score"

        return 0.5, f"unknown validator {vtype}"
