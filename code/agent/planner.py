"""LLM planning stage: a bounded tool-calling loop that ends with a structured ``submit_plan`` call."""
from __future__ import annotations

import copy
import json

from pydantic import BaseModel, Field, ValidationError

from . import llm, prompts, tools
from .analysis import CaseAnalysis

MAX_TOOL_ROUNDS = 8


class Part(BaseModel):
    ad_id: str
    scope_id: str
    usd: float
    projected_outcomes: int | None = None


class Block(BaseModel):
    label: str
    parts: list[Part]
    projected_outcomes: int | None = None
    projected_secondary_numerator: int | None = None
    projected_secondary_denominator: int | None = None
    conflicts_with: list[str] = Field(default_factory=list)
    source: str = ""


class SharedCap(BaseModel):
    ad_ids: list[str] = Field(default_factory=list)
    scope_ids: list[str] = Field(default_factory=list)
    cap_usd: float
    source: str = ""
    label: str = ""


class Exclusion(BaseModel):
    id: str
    reason: str


class PairExclusion(BaseModel):
    ad_id: str
    scope_id: str
    reason: str


class UnitValue(BaseModel):
    ad_id: str
    value_usd: float
    source: str = ""


class Plan(BaseModel):
    objective_understanding: str
    allocation_mode: str = "greedy"  # greedy | blocks | hold
    excluded_scopes: list[Exclusion] = Field(default_factory=list)
    excluded_ads: list[Exclusion] = Field(default_factory=list)
    excluded_pairs: list[PairExclusion] = Field(default_factory=list)
    unit_value_by_ad: list[UnitValue] = Field(default_factory=list)
    min_confirmed_outcomes: int | None = None
    secondary_bounds: list[dict] = Field(default_factory=list)
    shared_caps: list[SharedCap] = Field(default_factory=list)
    blocks: list[Block] = Field(default_factory=list)
    max_blocks: int = 1
    hold_reason: str = ""
    wants_creative_recommendation: bool = False
    wants_test_proposal: bool = False
    completed_tests_to_report: list[str] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)


def plan_schema() -> dict:
    s = Plan.model_json_schema()
    return _inline(s)


def _inline(schema: dict) -> dict:
    """Inline $defs so the schema works as a Gemini function parameter schema."""
    defs = schema.get("$defs", {})

    def walk(x):
        if isinstance(x, dict):
            if "$ref" in x:
                return walk(copy.deepcopy(defs[x["$ref"].split("/")[-1]]))
            out = {}
            for k, v in x.items():
                if k in ("$defs", "title", "default"):
                    continue
                if k == "anyOf":
                    non_null = [walk(i) for i in v if i.get("type") != "null"]
                    if len(non_null) == 1:
                        merged = dict(non_null[0])
                        merged["nullable"] = True
                        out.update(merged)
                        continue
                    out[k] = non_null
                    continue
                out[k] = walk(v)
            return out
        if isinstance(x, list):
            return [walk(i) for i in x]
        return x
    return walk(schema)


def _declarations():
    from google.genai import types
    S = types.Schema
    T = types.Type
    decl = [
        types.FunctionDeclaration(name="get_delivery_reports", description="All outcome, funnel and secondary reports for one delivery (any scope, including peer/reference deliveries), with cutoff visibility and measurement definitions.",
                                  parameters=S(type=T.OBJECT, properties={"delivery_id": S(type=T.STRING)}, required=["delivery_id"])),
        types.FunctionDeclaration(name="get_ad_creative", description="Ad copy, CTA and an inspection of the actual image/video media (vision model, cached).",
                                  parameters=S(type=T.OBJECT, properties={"ad_id": S(type=T.STRING)}, required=["ad_id"])),
        types.FunctionDeclaration(name="get_ab_test", description="Completed A/B comparison: arms, assigned deliveries, what changed, what was held fixed, per-arm primary and secondary results.",
                                  parameters=S(type=T.OBJECT, properties={"comparison_id": S(type=T.STRING)}, required=["comparison_id"])),
        types.FunctionDeclaration(name="get_video_segments", description="Timestamped playback retention and CTA clicks per segment for a video delivery.",
                                  parameters=S(type=T.OBJECT, properties={"delivery_id": S(type=T.STRING)}, required=["delivery_id"])),
        types.FunctionDeclaration(name="get_peer_context", description="Competitor (peer) ads linked to this campaign and their deliveries, for benchmarks/ideas only.",
                                  parameters=S(type=T.OBJECT, properties={})),
        types.FunctionDeclaration(name="calculate", description="Evaluate an arithmetic expression exactly (+ - * / // % ** min max round floor ceil abs).",
                                  parameters=S(type=T.OBJECT, properties={"expression": S(type=T.STRING)}, required=["expression"])),
        types.FunctionDeclaration(name="simulate_plan", description="Run the budget optimizer under a proposed plan (same fields as submit_plan) and return the allocation.",
                                  parameters_json_schema=plan_schema()),
        types.FunctionDeclaration(name="submit_plan", description="Submit the final plan (call exactly once, at the end).",
                                  parameters_json_schema=plan_schema()),
    ]
    return [types.Tool(function_declarations=decl)]


def analysis_for(ds, case_id: str, plan: dict | Plan | None) -> CaseAnalysis:
    if isinstance(plan, Plan):
        plan = plan.model_dump()
    plan = plan or {}
    ov = {
        "excluded_scopes": [e["id"] for e in plan.get("excluded_scopes") or []],
        "excluded_ads": [e["id"] for e in plan.get("excluded_ads") or []],
        "unit_value_by_ad": {u["ad_id"]: u["value_usd"] for u in plan.get("unit_value_by_ad") or []},
        "min_confirmed_outcomes": plan.get("min_confirmed_outcomes"),
        "secondary_bounds": {(b["scope_id"], b["ad_id"]): b for b in plan.get("secondary_bounds") or []},
    }
    an = CaseAnalysis(ds, case_id, ov)
    pairs = {(p["scope_id"], p["ad_id"]): p["reason"] for p in plan.get("excluded_pairs") or []}
    for c in an.candidates:
        if (c.scope_id, c.ad_id) in pairs and c.fundable:
            c.fundable = False
            c.exclusion = "excluded by planner: " + pairs[(c.scope_id, c.ad_id)]
    return an


def _norm_plan(args: dict) -> Plan:
    args = json.loads(json.dumps(args, default=str))
    try:
        return Plan.model_validate(args)
    except ValidationError:
        # tolerate partially-filled optional lists
        clean = {k: v for k, v in args.items() if v not in (None, "")}
        return Plan.model_validate(clean)


def run_planner(ds, case_id: str, feedback: str | None = None, trace: list | None = None) -> tuple[Plan, list]:
    from google.genai import types

    base = CaseAnalysis(ds, case_id)
    ov = tools.overview(base)
    trace = trace if trace is not None else []
    retrieved: list = []
    user = ("Plan this request. Evidence overview (deterministic engine output):\n" + tools.dumps(ov))
    if feedback:
        user += "\n\nAn independent reviewer rejected the previous plan for these reasons; address them:\n" + feedback
    contents = [types.Content(role="user", parts=[types.Part(text=user)])]
    tl = _declarations()
    plan: Plan | None = None
    for rnd in range(MAX_TOOL_ROUNDS + 1):
        if rnd == MAX_TOOL_ROUNDS:
            contents.append(types.Content(role="user", parts=[types.Part(text="Tool budget exhausted. Call submit_plan now.")]))
        out = llm.generate(contents, system=prompts.PLANNER_SYSTEM, tools=tl, cache_tag=f"plan:{case_id}:{bool(feedback)}")
        trace.append({"stage": "planner", "round": rnd, "usage": out["usage"], "cached": out.get("cached"),
                      "text": out["text"][:2000], "function_calls": out["function_calls"]})
        if not out["function_calls"]:
            contents.append(types.Content(role="model", parts=[types.Part(text=out["text"] or "(no text)")]))
            contents.append(types.Content(role="user", parts=[types.Part(text="Call submit_plan with the final plan now.")]))
            continue
        contents.append(types.Content(role="model", parts=[types.Part.model_validate(p) for p in out["raw_parts"]]))
        responses = []
        for fc in out["function_calls"]:
            name, args = fc["name"], fc["args"]
            if name == "submit_plan":
                try:
                    plan = _norm_plan(args)
                    trace.append({"stage": "planner", "submitted_plan": plan.model_dump()})
                except ValidationError as e:
                    responses.append(types.Part.from_function_response(name=name, response={"error": str(e)[:800]}))
                    continue
                return plan, retrieved
            try:
                result = _dispatch(ds, case_id, base, name, args)
            except Exception as e:  # noqa: BLE001
                result = {"error": f"{type(e).__name__}: {e}"}
            retrieved.append({"tool": name, "args": args, "result": result})
            trace.append({"stage": "tool", "tool": name, "args": args, "result_preview": tools.dumps(result)[:1500]})
            responses.append(types.Part.from_function_response(name=name, response={"result": json.loads(tools.dumps(result))}))
        if responses:
            contents.append(types.Content(role="user", parts=responses))
    raise llm.LLMUnavailable("planner did not submit a plan")


def _dispatch(ds, case_id: str, base: CaseAnalysis, name: str, args: dict):
    if name == "get_delivery_reports":
        return tools.get_delivery_reports(base, args["delivery_id"])
    if name == "get_ad_creative":
        return tools.get_ad_creative(base, args["ad_id"])
    if name == "get_ab_test":
        return tools.get_ab_test(base, args["comparison_id"])
    if name == "get_video_segments":
        return tools.get_video_segments(base, args["delivery_id"])
    if name == "get_peer_context":
        return tools.get_peer_context(base)
    if name == "calculate":
        return tools.calculate(str(args.get("expression", "")))
    if name == "simulate_plan":
        p = _norm_plan(args).model_dump()
        return tools.simulate_plan(lambda pl: analysis_for(ds, case_id, pl), p)
    return {"error": f"unknown tool {name}"}
