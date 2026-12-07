"""Transparent multi-provider API proxy for Anthropic, Google Gemini, and OpenAI."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
from fastapi import APIRouter, BackgroundTasks, Request, Response
from fastapi.responses import StreamingResponse

from airtrain.compiler.attribution import AttributionService
from airtrain.compiler.context_compiler import CompiledContext, ContextCompiler, detect_model_family
from airtrain.db.store import AirTrainStore


def _extract_last_user_text_anthropic(body: dict[str, Any]) -> str:
    for msg in reversed(body.get("messages", [])):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                )
    return ""


def _inject_anthropic_system(body: dict[str, Any], compiled_text: str) -> dict[str, Any]:
    out = dict(body)
    existing = out.get("system")
    if not existing:
        out["system"] = compiled_text
    elif isinstance(existing, str):
        out["system"] = f"{compiled_text}\n\n{existing}"
    elif isinstance(existing, list):
        out["system"] = [{"type": "text", "text": compiled_text}, *existing]
    return out


def _extract_last_user_text_gemini(body: dict[str, Any]) -> str:
    for item in reversed(body.get("contents", [])):
        if item.get("role", "user") == "user":
            parts = item.get("parts", [])
            return " ".join(p.get("text", "") for p in parts if isinstance(p, dict) and "text" in p)
    return ""


def _inject_gemini_system(body: dict[str, Any], compiled_text: str) -> dict[str, Any]:
    out = dict(body)
    sys_inst = dict(out.get("systemInstruction") or {})
    parts = list(sys_inst.get("parts") or [])
    sys_inst["parts"] = [{"text": compiled_text}, *parts]
    out["systemInstruction"] = sys_inst
    return out


def _extract_last_user_text_openai(body: dict[str, Any]) -> str:
    for msg in reversed(body.get("messages", [])):
        if msg.get("role") == "user":
            c = msg.get("content", "")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _inject_openai_system(body: dict[str, Any], compiled_text: str) -> dict[str, Any]:
    out = dict(body)
    msgs = list(out.get("messages") or [])
    if msgs and msgs[0].get("role") in ("system", "developer"):
        first = dict(msgs[0])
        first["content"] = f"{compiled_text}\n\n{first.get('content', '')}"
        msgs[0] = first
    else:
        msgs.insert(0, {"role": "system", "content": compiled_text})
    out["messages"] = msgs
    return out


def _forward_headers(req: Request, drop_extra: set[str] | None = None) -> dict[str, str]:
    skip = {"host", "content-length", "connection", "accept-encoding"} | (drop_extra or set())
    return {k: v for k, v in req.headers.items() if k.lower() not in skip}


def create_proxy_router(
    store: AirTrainStore,
    compiler: ContextCompiler | None = None,
    attribution: AttributionService | None = None,
) -> APIRouter:
    router = APIRouter(tags=["proxy"])
    comp = compiler or ContextCompiler(store)
    attr = attribution or AttributionService(store)

    def _is_internal(req: Request) -> bool:
        return req.headers.get("x-airtrain-internal") == "1" or req.headers.get("x-noesis-internal") == "1"

    def _log_async(
        provider: str,
        model: str,
        query: str,
        resp_summary: str,
        compiled: CompiledContext | None,
        project_scope: str,
        latency_ms: float,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        attr.log_trace(
            provider=provider,
            model=model,
            model_family=detect_model_family(model, provider),
            request_summary=query,
            response_summary=resp_summary,
            compiled_context=compiled.text if compiled else "",
            injected_kb_ids=compiled.kb_ids if compiled else [],
            injected_rule_ids=compiled.rule_ids if compiled else [],
            project_scope=project_scope,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

    @router.post("/v1/messages")
    async def proxy_anthropic_messages(request: Request, background_tasks: BackgroundTasks) -> Response:
        raw_body = await request.json()
        model = str(raw_body.get("model", "claude"))
        project_scope = request.headers.get("x-airtrain-project", "global")
        is_internal = _is_internal(request)

        compiled: CompiledContext | None = None
        query = _extract_last_user_text_anthropic(raw_body)
        payload = raw_body
        if not is_internal:
            compiled = await comp.compile(
                query=query,
                model_name=model,
                provider_hint="anthropic",
                project_scope=project_scope,
            )
            payload = _inject_anthropic_system(raw_body, compiled.text)

        upstream_url = f"{store.settings.anthropic_base_url.rstrip('/')}/v1/messages"
        headers = _forward_headers(request)
        t0 = time.perf_counter()

        if payload.get("stream"):
            client = httpx.AsyncClient(timeout=120.0)
            req = client.build_request("POST", upstream_url, headers=headers, json=payload)
            upstream_resp = await client.send(req, stream=True)

            async def sse_gen():
                chunks: list[bytes] = []
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        chunks.append(chunk)
                        yield chunk
                finally:
                    await upstream_resp.aclose()
                    await client.aclose()
                    if not is_internal:
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        preview = b"".join(chunks[:8]).decode("utf-8", errors="ignore")[:800]
                        _log_async("anthropic", model, query, preview, compiled, project_scope, elapsed)

            return StreamingResponse(
                sse_gen(),
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
            )

        async with httpx.AsyncClient(timeout=120.0) as client:
            upstream_resp = await client.post(upstream_url, headers=headers, json=payload)
        elapsed = (time.perf_counter() - t0) * 1000.0

        if not is_internal and upstream_resp.status_code < 400:
            try:
                data = upstream_resp.json()
                text_out = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
                usage = data.get("usage", {})
                background_tasks.add_task(
                    _log_async,
                    "anthropic",
                    model,
                    query,
                    text_out,
                    compiled,
                    project_scope,
                    elapsed,
                    int(usage.get("input_tokens", 0)),
                    int(usage.get("output_tokens", 0)),
                )
            except Exception:
                pass

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )

    @router.post("/v1beta/models/{model_path:path}")
    async def proxy_gemini(model_path: str, request: Request, background_tasks: BackgroundTasks) -> Response:
        raw_body = await request.json()
        model = model_path.split(":")[0] or "gemini"
        is_stream = "streamGenerateContent" in model_path
        project_scope = request.headers.get("x-airtrain-project", "global")
        is_internal = _is_internal(request)

        compiled: CompiledContext | None = None
        query = _extract_last_user_text_gemini(raw_body)
        payload = raw_body
        if not is_internal:
            compiled = await comp.compile(
                query=query,
                model_name=model,
                provider_hint="gemini",
                project_scope=project_scope,
            )
            payload = _inject_gemini_system(raw_body, compiled.text)

        upstream_url = f"{store.settings.gemini_base_url.rstrip('/')}/v1beta/models/{model_path}"
        headers = _forward_headers(request)
        params = dict(request.query_params)
        t0 = time.perf_counter()

        if is_stream:
            client = httpx.AsyncClient(timeout=120.0)
            req = client.build_request("POST", upstream_url, headers=headers, params=params, json=payload)
            upstream_resp = await client.send(req, stream=True)

            async def sse_gen():
                chunks: list[bytes] = []
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        chunks.append(chunk)
                        yield chunk
                finally:
                    await upstream_resp.aclose()
                    await client.aclose()
                    if not is_internal:
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        preview = b"".join(chunks[:8]).decode("utf-8", errors="ignore")[:800]
                        _log_async("gemini", model, query, preview, compiled, project_scope, elapsed)

            return StreamingResponse(
                sse_gen(),
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
            )

        async with httpx.AsyncClient(timeout=120.0) as client:
            upstream_resp = await client.post(upstream_url, headers=headers, params=params, json=payload)
        elapsed = (time.perf_counter() - t0) * 1000.0

        if not is_internal and upstream_resp.status_code < 400:
            try:
                data = upstream_resp.json()
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text_out = "".join(p.get("text", "") for p in parts)
                meta = data.get("usageMetadata", {})
                background_tasks.add_task(
                    _log_async,
                    "gemini",
                    model,
                    query,
                    text_out,
                    compiled,
                    project_scope,
                    elapsed,
                    int(meta.get("promptTokenCount", 0)),
                    int(meta.get("candidatesTokenCount", 0)),
                )
            except Exception:
                pass

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )

    @router.post("/v1/chat/completions")
    async def proxy_openai_chat(request: Request, background_tasks: BackgroundTasks) -> Response:
        raw_body = await request.json()
        model = str(raw_body.get("model", "gpt-4o"))
        project_scope = request.headers.get("x-airtrain-project", "global")
        is_internal = _is_internal(request)

        compiled: CompiledContext | None = None
        query = _extract_last_user_text_openai(raw_body)
        payload = raw_body
        if not is_internal:
            compiled = await comp.compile(
                query=query,
                model_name=model,
                provider_hint="openai",
                project_scope=project_scope,
            )
            payload = _inject_openai_system(raw_body, compiled.text)

        upstream_url = f"{store.settings.openai_base_url.rstrip('/')}/v1/chat/completions"
        headers = _forward_headers(request)
        t0 = time.perf_counter()

        if payload.get("stream"):
            client = httpx.AsyncClient(timeout=120.0)
            req = client.build_request("POST", upstream_url, headers=headers, json=payload)
            upstream_resp = await client.send(req, stream=True)

            async def sse_gen():
                chunks: list[bytes] = []
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        chunks.append(chunk)
                        yield chunk
                finally:
                    await upstream_resp.aclose()
                    await client.aclose()
                    if not is_internal:
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        preview = b"".join(chunks[:8]).decode("utf-8", errors="ignore")[:800]
                        _log_async("openai", model, query, preview, compiled, project_scope, elapsed)

            return StreamingResponse(
                sse_gen(),
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
            )

        async with httpx.AsyncClient(timeout=120.0) as client:
            upstream_resp = await client.post(upstream_url, headers=headers, json=payload)
        elapsed = (time.perf_counter() - t0) * 1000.0

        if not is_internal and upstream_resp.status_code < 400:
            try:
                data = upstream_resp.json()
                text_out = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                background_tasks.add_task(
                    _log_async,
                    "openai",
                    model,
                    query,
                    text_out,
                    compiled,
                    project_scope,
                    elapsed,
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
            except Exception:
                pass

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )

    return router
