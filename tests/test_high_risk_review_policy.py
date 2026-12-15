from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ai_brain.base_model import Action, DecisionOutput
from config.settings import settings
from core.model_runtime import HIGH_RISK_REVIEW_TOKEN_CAP
from services.entry_high_risk_review import (
    EntryHighRiskReviewGatePolicy,
    validate_cloud_reviewer_route,
)
from services.high_risk_review_service import (
    HighRiskReviewGatewayError,
    HighRiskReviewService,
)
from services.normal_paper_trade import (
    NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION,
    build_normal_paper_trade_contract,
)
from tests.normal_paper_test_fixtures import paper_quality_permissions
from web_dashboard.api import settings_api


@pytest.fixture
def high_risk_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "high_risk_review_enabled", True)
    monkeypatch.setattr(settings, "high_risk_review_api_base", "https://api.deepseek.com")
    monkeypatch.setattr(settings, "high_risk_review_api_key", "test-review-key")
    monkeypatch.setattr(settings, "high_risk_review_model", "deepseek-reasoner")
    monkeypatch.setattr(settings, "high_risk_review_model_revision", "2026-08-01")
    monkeypatch.setattr(settings, "high_risk_review_timeout_seconds", 12.0)
    monkeypatch.setattr(settings, "high_risk_review_max_tokens", 420)
    monkeypatch.setattr(settings, "high_risk_review_circuit_breaker_failures", 1)
    monkeypatch.setattr(settings, "high_risk_review_circuit_breaker_cooldown_seconds", 60.0)


def _paper_quality_observation_decision() -> DecisionOutput:
    permission = paper_quality_permissions()["local_ml"]
    permission.update(
        {
            "paper_execution_permission": False,
            "paper_execution_reason": "average_fee_after_return_not_positive",
            "paper_execution_blockers": ["average_fee_after_return_not_positive"],
            "paper_execution_evidence": {"sample_count": 0},
        }
    )
    contract = build_normal_paper_trade_contract(
        symbol="ETH/USDT",
        side="long",
        selection_reason="paper_quality_observation",
        direction_support={
            "eligible": True,
            "selected_side": "long",
            "prediction_horizon_minutes": 30.0,
            "expected_net_return_pct": 0.2,
            "objective_net_return_pct": -0.1,
            "loss_probability": 0.4,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": {"local_ml": permission},
            "paper_quality_observation_only": True,
            "paper_quality_observation_reasons": [
                "average_fee_after_return_not_positive"
            ],
            "strong_expert_opposition": False,
        },
    )
    return DecisionOutput(
        model_name="ensemble_trader",
        symbol="ETH/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="bounded paper observation",
        position_size_pct=0.01,
        suggested_leverage=1.0,
        raw_response={
            "opinions": [{"action": "long"}, {"action": "short"}],
            "normal_paper_trade": contract,
            "profit_risk_sizing": {
                "execution_scope": "paper_only",
                "production_permission": False,
                "production_eligible": True,
                "paper_quality_observation_mode": True,
                "single_trade_risk_fraction_cap": contract[
                    "single_trade_risk_fraction_cap"
                ],
                "final_leverage": 1.0,
            },
        },
    )


def _v10_quality_observation_decision() -> DecisionOutput:
    permission = paper_quality_permissions()["local_ml"]
    permission.update(
        {
            "paper_execution_permission": False,
            "paper_execution_reason": "average_fee_after_return_not_positive",
            "paper_execution_blockers": ["average_fee_after_return_not_positive"],
            "paper_execution_evidence": {"sample_count": 0},
        }
    )
    contract = build_normal_paper_trade_contract(
        symbol="ARB/USDT",
        side="short",
        selection_reason="paper_quality_observation",
        direction_support={
            "eligible": True,
            "selected_side": "short",
            "prediction_horizon_minutes": 30.0,
            "expected_net_return_pct": 0.0241367,
            "objective_net_return_pct": -0.686895,
            "loss_probability": 0.4851,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": {"local_ml": permission},
            "paper_quality_observation_only": True,
            "paper_quality_observation_reasons": [
                "average_fee_after_return_not_positive"
            ],
            "strong_expert_opposition": False,
        },
    )
    return DecisionOutput(
        model_name="ensemble_trader",
        symbol="ARB/USDT",
        action=Action.SHORT,
        confidence=0.5149,
        reasoning="bounded paper observation",
        position_size_pct=0.015,
        suggested_leverage=1.0,
        raw_response={
            "opinions": [{"action": "short"}, {"action": "long"}],
            "opportunity_score": {
                "expected_net_return_pct": -0.1278,
                "return_lcb_pct": -0.9,
                "server_profit_loss_probability": 0.0,
                "tail_risk_score": 0.0,
            },
            "entry_candidate_evidence": {
                "short": {
                    "expected_net_return_pct": -0.1278,
                    "return_lcb_pct": -0.9,
                    "loss_probability": 0.0,
                }
            },
            "normal_paper_trade": contract,
            "profit_risk_sizing": {
                "execution_scope": "paper_only",
                "production_permission": False,
                "production_eligible": True,
                "paper_quality_observation_mode": True,
                "single_trade_risk_fraction_cap": contract[
                    "single_trade_risk_fraction_cap"
                ],
                "final_leverage": 1.0,
                "final_notional_usdt": 151.48378364,
            },
        },
    )


@pytest.mark.parametrize(
    ("api_base", "model", "revision", "api_key", "error"),
    [
        ("http://127.0.0.1:18002/v1", "review-model", "2026-08-01", "key", "cloud_reviewer_requires_https_without_credentials"),
        ("https://127.0.0.1:18002/v1", "review-model", "2026-08-01", "key", "cloud_reviewer_must_not_use_loopback"),
        ("https://review.example", "deepseek-r1-14b-risk", "2026-08-01", "key", "retired_local_reviewer_model"),
        ("https://review.example", "review-model", "unknown", "key", "cloud_reviewer_identity_placeholder"),
    ],
)
def test_cloud_reviewer_route_rejects_non_production_routes(
    api_base: str,
    model: str,
    revision: str,
    api_key: str,
    error: str,
) -> None:
    valid, reason = validate_cloud_reviewer_route(api_base, model, revision, api_key)
    assert valid is False
    assert reason == error


def test_cloud_reviewer_route_accepts_verified_public_https_identity() -> None:
    valid, reason = validate_cloud_reviewer_route(
        "https://review.example/v1",
        "provider-risk-review-v2",
        "2026-08-01",
        "review-key",
    )
    assert valid is True
    assert reason == ""


def test_cloud_reviewer_route_accepts_provider_managed_revision() -> None:
    valid, reason = validate_cloud_reviewer_route(
        "https://review.example/v1",
        "provider-risk-review-v2",
        "",
        "review-key",
    )
    assert valid is True
    assert reason == ""


@pytest.mark.asyncio
async def test_cloud_reviewer_connection_verifies_chat_when_revision_is_provider_managed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[tuple[str, str]] = []

    class FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeClient:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def get(self, url: str, **_kwargs: Any) -> httpx.Response:
            requests.append(("GET", url))
            return httpx.Response(200, json={"data": [{"id": "provider-risk-review-v2"}]})

        async def post(self, url: str, **_kwargs: Any) -> httpx.Response:
            requests.append(("POST", url))
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(settings_api.httpx, "AsyncClient", FakeClient)

    result = await settings_api.test_high_risk_review_connection(
        settings_api.CloudReviewerTestRequest(
            api_base="https://review.example/v1",
            api_key="review-key",
            model="provider-risk-review-v2",
            revision="",
        )
    )

    assert result["success"] is True
    assert result["effective_revision"] == "provider-managed"
    assert requests == [
        ("GET", "https://review.example/v1/models"),
        ("POST", "https://review.example/v1/chat/completions"),
    ]


@pytest.mark.asyncio
async def test_cloud_reviewer_connection_uses_chat_when_model_catalog_is_restricted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_headers: dict[str, str] = {}

    class FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeClient:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def get(self, _url: str, **_kwargs: Any) -> httpx.Response:
            return httpx.Response(401, json={"error": "catalog restricted"})

        async def post(self, _url: str, **kwargs: Any) -> httpx.Response:
            captured_headers.update(kwargs.get("headers") or {})
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(settings_api.httpx, "AsyncClient", FakeClient)

    result = await settings_api.test_high_risk_review_connection(
        settings_api.CloudReviewerTestRequest(
            api_base="https://review.example/v1",
            api_key="review-key",
            model="provider-risk-review-v2",
        )
    )

    assert result["success"] is True
    assert result["identity_source"] == "chat_probe"
    assert captured_headers == {
        "Authorization": "Bearer review-key",
        "X-API-Key": "review-key",
        "api-key": "review-key",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "returned", "code", "content", "status"),
    [
        (False, "review-v2", 200, "OK", "ready"),
        (False, None, 200, "OK", "model_identity_missing"),
        (False, "review-v1", 200, "OK", "model_identity_mismatch"),
        (True, "review-v1", 200, "OK", "model_identity_mismatch"),
        (False, "review-v2", 200, "", "invalid_response"),
        (False, None, 403, "", "chat_probe_http_error"),
        (False, None, 404, "", "chat_probe_http_error"),
    ],
)
async def test_cloud_reviewer_chat_identity_with_partial_catalog(
    monkeypatch: pytest.MonkeyPatch,
    listed: bool,
    returned: str | None,
    code: int,
    content: str,
    status: str,
) -> None:
    calls = []
    saved = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "review-v2" if listed else "other"}]})
        assert json.loads(request.content)["model"] == "review-v2"
        body = {"choices": [{"message": {"content": content}}]}
        if returned is not None:
            body["model"] = returned
        return httpx.Response(code, json=body)

    def save(**kwargs: Any) -> dict[str, Any]:
        saved.append(kwargs["identity_source"])
        return {"verified_at": "now"}

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(settings_api.httpx, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(settings_api, "save_cloud_reviewer_verification", save)
    result = await settings_api.test_high_risk_review_connection(
        settings_api.CloudReviewerTestRequest(
            api_base="https://review.example/v1", api_key="review-key", model="review-v2"
        )
    )
    assert calls == ["/v1/models", "/v1/chat/completions"]
    assert result["status"] == status
    assert result["status_code"] == code
    assert result["success"] is (status == "ready")
    assert saved == (["chat_probe"] if status == "ready" else [])


class CapturingReviewer(HighRiskReviewService):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []

    async def call_model(
        self,
        *,
        api_base: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        use_json_mode: bool,
        max_tokens: int,
        request_timeout: float,
    ) -> tuple[dict[str, Any], str, dict[str, Any]]:
        self.calls.append(
            {
                "api_base": api_base,
                "api_key": api_key,
                "model": model,
                "messages": messages,
                "use_json_mode": use_json_mode,
                "max_tokens": max_tokens,
                "request_timeout": request_timeout,
            }
        )
        return (
            {},
            '{"approved": true, "confidence": 0.91, "reason": "证据尚可，允许小心执行"}',
            {"finish_reason": "stop", "usage": {"completion_tokens": 32}},
        )


class _CapturingAsyncClient:
    requests: list[dict[str, Any]] = []

    def __init__(self, timeout: float) -> None:
        self.timeout = timeout

    async def __aenter__(self) -> _CapturingAsyncClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any],
    ) -> httpx.Response:
        self.requests.append(
            {
                "timeout": self.timeout,
                "url": url,
                "headers": headers,
                "json": json,
            }
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"approved": true, "confidence": 0.8, "reason": "ok"}'
                        },
                    }
                ],
                "usage": {"completion_tokens": 12},
            },
            request=httpx.Request("POST", url),
        )


class DeadlineReviewer(HighRiskReviewService):
    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0
        self.calls: list[float] = []

    def _monotonic_seconds(self) -> float:
        return self.now

    async def call_model(
        self,
        *,
        api_base: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        use_json_mode: bool,
        max_tokens: int,
        request_timeout: float,
    ) -> tuple[dict[str, Any], str, dict[str, Any]]:
        self.calls.append(request_timeout)
        self.now = 13.0
        return ({}, "", {"finish_reason": "length"})


@pytest.mark.asyncio
async def test_high_risk_review_service_uses_short_timeout_and_token_cap(
    high_risk_settings: None,
) -> None:
    reviewer = CapturingReviewer()
    request_kwargs = {
        "api_base": "https://api.deepseek.com",
        "api_" + "key": settings.high_risk_review_api_key,
        "model": "deepseek-reasoner",
    }

    result = await reviewer.review_trade(
        {"symbol": "BTC/USDT", "side": "long"},
        **request_kwargs,
    )

    assert result.approved is True
    assert len(reviewer.calls) == 1
    assert reviewer.calls[0]["api_base"] == "https://api.deepseek.com"
    assert reviewer.calls[0]["api_key"] == "test-review-key"
    assert reviewer.calls[0]["request_timeout"] == pytest.approx(12.0, abs=0.01)
    assert reviewer.calls[0]["max_tokens"] == 420
    assert reviewer.calls[0]["use_json_mode"] is True
    assert reviewer.failure_count == 0


@pytest.mark.asyncio
async def test_high_risk_review_runtime_caps_oversized_setting(
    high_risk_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "high_risk_review_max_tokens", HIGH_RISK_REVIEW_TOKEN_CAP + 400)
    reviewer = CapturingReviewer()

    await reviewer.review_trade(
        {"symbol": "BTC/USDT", "side": "long"},
        api_base="https://api.deepseek.com",
        api_key=settings.high_risk_review_api_key,
        model="deepseek-reasoner",
    )

    assert reviewer.calls[0]["max_tokens"] == HIGH_RISK_REVIEW_TOKEN_CAP


@pytest.mark.asyncio
async def test_high_risk_review_retries_share_total_timeout_budget(
    high_risk_settings: None,
) -> None:
    reviewer = DeadlineReviewer()

    with pytest.raises(TimeoutError, match="exceeded total timeout"):
        await reviewer.review_trade(
            {"symbol": "BTC/USDT", "side": "long"},
            api_base="https://api.deepseek.com",
            api_key=settings.high_risk_review_api_key,
            model="deepseek-reasoner",
        )

    assert len(reviewer.calls) == 1
    assert reviewer.calls[0] == 12.0


@pytest.mark.asyncio
async def test_high_risk_review_normalizes_english_reason_to_chinese(
    high_risk_settings: None,
) -> None:
    class EnglishReasonReviewer(HighRiskReviewService):
        async def call_model(
            self,
            *,
            api_base: str,
            api_key: str,
            model: str,
            messages: list[dict[str, str]],
            use_json_mode: bool,
            max_tokens: int,
            request_timeout: float,
        ) -> tuple[dict[str, Any], str, dict[str, Any]]:
            return (
                {},
                (
                    '{"approved": false, "confidence": 0.34, '
                    '"reason": "Expected net profit is poor, risk is asymmetric, or evidence conflicts."}'
                ),
                {"finish_reason": "stop"},
            )

    result = await EnglishReasonReviewer().review_trade(
        {"symbol": "BTC/USDT", "side": "long"},
        api_base="https://api.deepseek.com",
        api_key=settings.high_risk_review_api_key,
        model="deepseek-reasoner",
    )

    assert result.approved is False
    assert result.reason == "预期净收益偏弱、风险收益不对称、证据存在冲突。"


def test_high_risk_review_extracts_json_from_reasoning_and_list_content() -> None:
    reviewer = HighRiskReviewService()

    reasoning_content, metadata = reviewer.extract_content(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "",
                        "reasoning_content": '```json\n{"approved": false, "reason": "冲突"}\n```',
                    },
                }
            ],
            "usage": {"completion_tokens": 16},
        }
    )
    list_content, _ = reviewer.extract_content(
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"text": "prefix"},
                            {"text": '{"approved": true, "reason": "ok"}'},
                        ]
                    }
                }
            ]
        }
    )

    assert reasoning_content == '{"approved": false, "reason": "冲突"}'
    assert metadata["finish_reason"] == "stop"
    assert metadata["usage"] == {"completion_tokens": 16}
    assert list_content == '{"approved": true, "reason": "ok"}'


def test_high_risk_review_records_reasoning_strip_metadata() -> None:
    reviewer = HighRiskReviewService()

    content, metadata = reviewer.extract_content(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '<think>hidden</think>{"approved": false, "reason": "risk"}'
                    },
                }
            ],
            "usage": {"completion_tokens": 128},
        }
    )

    assert content == '{"approved": false, "reason": "risk"}'
    assert metadata["raw_has_think_tag"] is True
    assert metadata["reasoning_stripped"] is True


def test_high_risk_review_auth_failure_is_redacted() -> None:
    leaked_value = "abcdefghijklmnopqrstuvwxyz123456"
    response = httpx.Response(
        401,
        json={"detail": f"Authorization: Bearer {leaked_value} is invalid"},
        request=httpx.Request("POST", "https://review.example.invalid/v1/chat/completions"),
    )

    with pytest.raises(RuntimeError) as exc_info:
        HighRiskReviewService()._parse_response(response)

    message = str(exc_info.value)
    assert "HTTP 401" in message
    assert "HIGH_RISK_REVIEW_API_KEY" in message
    assert leaked_value not in message
    assert "Authorization: ***" in message


@pytest.mark.parametrize(
    ("status_code", "category", "retryable"),
    [(429, "rate_limited", True), (500, "provider_server_error", True), (400, "provider_http_error", False)],
)
def test_high_risk_review_gateway_classifies_provider_http_failures(
    status_code: int,
    category: str,
    retryable: bool,
) -> None:
    response = httpx.Response(
        status_code,
        json={"error": "provider failure"},
        request=httpx.Request("POST", "https://review.example.invalid/v1/chat/completions"),
    )
    with pytest.raises(HighRiskReviewGatewayError) as exc_info:
        HighRiskReviewService()._parse_response(response)
    assert exc_info.value.category == category
    assert exc_info.value.retryable is retryable
    assert exc_info.value.status_code == status_code


@pytest.mark.asyncio
async def test_high_risk_review_retries_retryable_gateway_failure_with_shared_budget(
    high_risk_settings: None,
) -> None:
    class RetryReviewer(HighRiskReviewService):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def call_model(self, **_kwargs: Any) -> tuple[dict[str, Any], str, dict[str, Any]]:
            self.calls += 1
            if self.calls == 1:
                raise HighRiskReviewGatewayError(
                    "provider busy",
                    category="provider_server_error",
                    status_code=503,
                    retryable=True,
                )
            return (
                {},
                '{"approved": false, "confidence": 0.8, "reason": "风险过高"}',
                {"finish_reason": "stop"},
            )

    reviewer = RetryReviewer()
    result = await reviewer.review_trade(
        {"symbol": "BTC/USDT", "side": "long"},
        api_base="https://review.example.invalid/v1",
        api_key="review-key",
        model="review-model",
    )
    assert reviewer.calls == 2
    assert result.approved is False
    assert result.attempts[0]["error_category"] == "provider_server_error"


def test_high_risk_review_circuit_payload_exposes_redacted_last_failure(
    high_risk_settings: None,
) -> None:
    leaked_value = "abcdefghijklmnopqrstuvwxyz123456"
    reviewer = HighRiskReviewService()

    reviewer.record_failure(f"Authorization: Bearer {leaked_value} failed")
    payload = reviewer.circuit_payload()

    assert payload is not None
    assert payload["status"] == "circuit_open"
    assert payload["last_failure"] == "Authorization: *** failed"
    assert leaked_value not in str(payload)
    assert "Authorization: ***" in str(payload)


def test_high_risk_review_rejects_invalid_json_response() -> None:
    response = httpx.Response(
        200,
        text="not-json",
        request=httpx.Request("POST", "https://review.example.invalid/v1/chat/completions"),
    )

    with pytest.raises(RuntimeError, match="invalid JSON"):
        HighRiskReviewService()._parse_response(response)


def test_high_risk_review_rejects_non_object_json_response() -> None:
    response = httpx.Response(
        200,
        json=["not", "an", "object"],
        request=httpx.Request("POST", "https://review.example.invalid/v1/chat/completions"),
    )

    with pytest.raises(RuntimeError, match="non-object JSON payload"):
        HighRiskReviewService()._parse_response(response)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('{"approved":"false","confidence":0.9,"reason":"异常"}', "approved"),
        ('{"approved":false,"confidence":1.2,"reason":"异常"}', "confidence"),
        ('{"approved":false,"confidence":0.9,"reason":123}', "reason"),
    ],
)
async def test_high_risk_review_rejects_invalid_result_schema(
    content: str,
    message: str,
) -> None:
    class InvalidSchemaReviewer(HighRiskReviewService):
        async def call_model(self, **_kwargs: Any) -> tuple[dict[str, Any], str, dict[str, Any]]:
            return {}, content, {"finish_reason": "stop"}

    with pytest.raises(ValueError, match=message):
        await InvalidSchemaReviewer().review_trade(
            {"symbol": "BTC/USDT", "side": "long"},
            api_base="https://review.example.invalid/v1",
            api_key="review-key",
            model="review-model",
        )


@pytest.mark.asyncio
async def test_high_risk_review_call_model_enforces_runtime_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _CapturingAsyncClient.requests = []
    monkeypatch.setattr(httpx, "AsyncClient", _CapturingAsyncClient)

    _, content, _ = await HighRiskReviewService().call_model(
        api_base="https://review.example.invalid/v1",
        api_key="test-" + "review-key",
        model="deepseek-reasoner",
        messages=[{"role": "user", "content": "return json only"}],
        use_json_mode=True,
        max_tokens=HIGH_RISK_REVIEW_TOKEN_CAP + 500,
        request_timeout=9.0,
    )

    assert content
    request = _CapturingAsyncClient.requests[0]
    body = request["json"]
    assert request["timeout"] == 9.0
    assert body["max_tokens"] == HIGH_RISK_REVIEW_TOKEN_CAP
    assert body["response_format"] == {"type": "json_object"}
    assert body["thinking"] == {"type": "disabled"}


@pytest.mark.asyncio
async def test_high_risk_review_compacts_oversized_expected_net_breakdown(
    high_risk_settings: None,
) -> None:
    reviewer = CapturingReviewer()
    huge_note = "oversized-breakdown-marker" * 200
    components = [
        {
            "key": f"component_{index}",
            "available": True,
            "side": "long",
            "raw_return_pct": 0.35 + index,
            "weight": 0.1,
            "contribution_pct": 0.01,
            "large_debug_payload": huge_note,
        }
        for index in range(64)
    ]

    await reviewer.review_trade(
        {
            "symbol": "BTC/USDT",
            "side": "long",
            "confidence": 0.91,
            "position_size_pct": 0.12,
            "leverage": 12,
            "opportunity_score": {
                "expected_net_return_pct": 0.82,
                "profit_quality_ratio": 1.5,
                "expected_net_breakdown": {
                    "formula": "test",
                    "net_pct": 0.82,
                    "model_net_pct": 1.2,
                    "components": components,
                },
            },
        },
        api_base="https://api.deepseek.com",
        api_key=settings.high_risk_review_api_key,
        model="deepseek-reasoner",
    )

    user_content = reviewer.calls[0]["messages"][1]["content"]
    payload = json.loads(user_content)
    compact_components = (
        payload["opportunity_score"].get("expected_net_breakdown", {}).get("components", [])
    )
    assert len(user_content) <= 3000
    assert huge_note not in user_content
    assert len(compact_components) <= 8


@pytest.mark.asyncio
async def test_entry_high_risk_review_fail_closed_when_reviewer_rejects_or_fails(
    high_risk_settings: None,
) -> None:
    class ReviewerRejects:
        called = False

        async def review_trade(self, *_args: Any, **_kwargs: Any) -> Any:
            self.called = True
            return type(
                "Review",
                (),
                {"approved": False, "confidence": 0.9, "reason": "风险过高", "attempts": []},
            )()

    reviewer = ReviewerRejects()
    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="test",
        raw_response={
            "opinions": [
                {"action": "long"},
                {"action": "short"},
            ],
            "ml_signal": {"predictions": [{"best_side": "short"}]},
        },
    )

    result = await EntryHighRiskReviewGatePolicy(reviewer=reviewer).evaluate(
        decision,
        "paper",
        [],
    )

    assert result is not None
    assert result.passed is False
    assert result.blocker == "high_risk_review_rejected"
    assert reviewer.called is True
    review = decision.raw_response["high_risk_review"]
    assert review["read_only"] is False
    assert review["production_permission"] is False
    assert review["status"] == "rejected"
    assert review["hard_review_required"] is True
    assert review["expert_disagreement"] == 0.5
    assert review["ml_ai_direction_conflict"] is True


@pytest.mark.asyncio
async def test_entry_high_risk_review_blocks_on_timeout_and_annotates_fingerprint(
    high_risk_settings: None,
) -> None:
    class ReviewerTimeout:
        async def review_trade(self, *_args: Any, **_kwargs: Any) -> Any:
            raise TimeoutError("review timeout")

    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="test",
        raw_response={"opinions": [{"action": "long"}, {"action": "short"}]},
    )
    result = await EntryHighRiskReviewGatePolicy(reviewer=ReviewerTimeout()).evaluate(
        decision,
        "paper",
        [],
    )

    assert result is not None
    assert result.blocker == "high_risk_review_failed"
    review = decision.raw_response["high_risk_review"]
    assert review["status"] == "error_blocked"
    assert review["approved"] is False
    assert review["error_category"] == "reviewer_call_failed"
    assert review["input_fingerprint"]


@pytest.mark.asyncio
async def test_entry_high_risk_review_records_gateway_failure_category_and_attempts(
    high_risk_settings: None,
) -> None:
    class ReviewerUnavailable:
        async def review_trade(self, *_args: Any, **_kwargs: Any) -> Any:
            raise HighRiskReviewGatewayError(
                "provider overloaded",
                category="provider_server_error",
                status_code=503,
                retryable=True,
                attempts=[
                    {"attempt": 1, "error_category": "provider_server_error", "status_code": 503},
                    {"attempt": 2, "error_category": "provider_server_error", "status_code": 503},
                ],
            )

    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="test",
        raw_response={"opinions": [{"action": "long"}, {"action": "short"}]},
    )
    result = await EntryHighRiskReviewGatePolicy(reviewer=ReviewerUnavailable()).evaluate(
        decision,
        "paper",
        [],
    )
    assert result is not None and result.blocker == "high_risk_review_failed"
    review = decision.raw_response["high_risk_review"]
    assert review["error_category"] == "provider_server_error"
    assert review["provider_status_code"] == 503
    assert review["retry_count"] == 1
    assert len(review["attempts"]) == 2


@pytest.mark.asyncio
async def test_entry_high_risk_review_does_not_call_reviewer_for_ordinary_entry(
    high_risk_settings: None,
) -> None:
    class ReviewerMustNotRun:
        called = False

        async def review_trade(self, *_args: Any, **_kwargs: Any) -> Any:
            self.called = True
            raise AssertionError("ordinary entry must not call high-risk reviewer")

    reviewer = ReviewerMustNotRun()
    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="test",
        raw_response={"opportunity_score": {"expected_net_return_pct": 0.4}},
        position_size_pct=0.02,
        suggested_leverage=2.0,
    )

    result = await EntryHighRiskReviewGatePolicy(reviewer=reviewer).evaluate(
        decision,
        "paper",
        [],
    )

    assert result is not None and result.passed is True
    assert reviewer.called is False
    assert decision.raw_response["high_risk_review"]["status"] == "not_required"
    assert decision.raw_response["high_risk_review"]["approved"] is None


def test_v10_quality_observation_review_uses_signed_contract_metrics() -> None:
    decision = _v10_quality_observation_decision()
    policy = EntryHighRiskReviewGatePolicy()

    reasons = policy.trigger_reasons(decision, "paper")
    prompt = policy._prompt(decision, "paper", [], reasons, None)
    metrics = prompt["opportunity_score"]

    assert "non_positive_expected_net" not in reasons
    assert metrics["source"] == "normal_paper_trade_contract"
    assert metrics["side"] == "short"
    assert metrics["expected_net_return_pct"] == 0.0241367
    assert metrics["objective_net_return_pct"] == -0.686895
    assert metrics["loss_probability"] == 0.4851
    assert metrics["paper_quality_observation"] is True


def test_live_review_never_uses_normal_paper_contract_metrics() -> None:
    decision = _v10_quality_observation_decision()
    policy = EntryHighRiskReviewGatePolicy()

    reasons = policy.trigger_reasons(decision, "live")
    prompt = policy._prompt(decision, "live", [], reasons, None)
    metrics = prompt["opportunity_score"]

    assert "non_positive_expected_net" in reasons
    assert metrics["source"] == "entry_candidate_evidence"
    assert metrics["expected_net_return_pct"] == -0.1278
    assert metrics["paper_quality_observation"] is False


def test_tampered_v10_contract_cannot_override_review_metrics() -> None:
    decision = _v10_quality_observation_decision()
    decision.raw_response["normal_paper_trade"]["loss_probability"] = 0.1
    policy = EntryHighRiskReviewGatePolicy()

    reasons = policy.trigger_reasons(decision, "paper")
    prompt = policy._prompt(decision, "paper", [], reasons, None)
    metrics = prompt["opportunity_score"]

    assert "non_positive_expected_net" in reasons
    assert metrics["source"] == "entry_candidate_evidence"
    assert metrics["expected_net_return_pct"] == -0.1278
    assert metrics["loss_probability"] == 0.0


@pytest.mark.asyncio
async def test_entry_high_risk_review_does_not_annotate_non_entry() -> None:
    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.HOLD,
        confidence=0.8,
        reasoning="test",
        raw_response={},
    )

    await EntryHighRiskReviewGatePolicy().evaluate(decision, "paper", [])

    assert "high_risk_review" not in decision.raw_response


@pytest.mark.asyncio
async def test_paper_quality_observation_cannot_use_advisory_when_cloud_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "high_risk_review_enabled", False)
    decision = _paper_quality_observation_decision()

    result = await EntryHighRiskReviewGatePolicy().evaluate(decision, "paper", [])

    assert result is not None and result.passed is False
    assert result.blocker == "high_risk_review_config_missing"
    contract = EntryHighRiskReviewGatePolicy._paper_advisory_contract(decision, "paper")
    assert "normal_paper_trade_not_authorized" in contract["violations"]


@pytest.mark.asyncio
async def test_current_paper_advisory_accepts_dynamic_leverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "high_risk_review_enabled", False)
    decision = _paper_quality_observation_decision()
    decision.raw_response["normal_paper_trade"] = build_normal_paper_trade_contract(
        symbol=decision.symbol,
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support={
            "eligible": True,
            "selected_side": "long",
            "prediction_horizon_minutes": 30.0,
            "expected_net_return_pct": 0.4,
            "objective_net_return_pct": 0.2,
            "loss_probability": 0.25,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": paper_quality_permissions(),
            "strong_expert_opposition": False,
        },
    )
    decision.raw_response["profit_risk_sizing"].update(
        {
            "paper_quality_observation_mode": False,
            "expected_net_return_pct": 0.4,
            "return_lcb_pct": 0.2,
        }
    )
    decision.suggested_leverage = 2.0
    decision.raw_response["profit_risk_sizing"]["final_leverage"] = 2.0

    result = await EntryHighRiskReviewGatePolicy().evaluate(decision, "paper", [])

    assert result is not None and result.passed is True
    contract = decision.raw_response["high_risk_review"]["paper_advisory_contract"]
    assert contract["final_leverage"] == 2.0
    assert contract["dynamic_leverage_allowed"] is True


@pytest.mark.asyncio
async def test_live_never_uses_paper_advisory_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "high_risk_review_enabled", False)
    decision = _paper_quality_observation_decision()

    result = await EntryHighRiskReviewGatePolicy().evaluate(decision, "live", [])

    assert result is not None and result.passed is False
    assert result.blocker == "high_risk_review_config_missing"


@pytest.mark.asyncio
async def test_paper_advisory_fallback_rejects_contract_above_current_risk_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "high_risk_review_enabled", False)
    decision = _paper_quality_observation_decision()
    decision.raw_response["profit_risk_sizing"][
        "single_trade_risk_fraction_cap"
    ] = NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION + 0.00001

    result = await EntryHighRiskReviewGatePolicy().evaluate(decision, "paper", [])

    assert result is not None and result.passed is False
    assert result.blocker == "high_risk_review_config_missing"


@pytest.mark.asyncio
async def test_paper_quality_observation_reviewer_error_remains_blocking(
    high_risk_settings: None,
) -> None:
    class ReviewerTimeout:
        async def review_trade(self, *_args: Any, **_kwargs: Any) -> Any:
            raise TimeoutError("review timeout")

    decision = _paper_quality_observation_decision()
    result = await EntryHighRiskReviewGatePolicy(reviewer=ReviewerTimeout()).evaluate(
        decision,
        "paper",
        [],
    )

    assert result is not None and result.passed is False
    assert result.blocker == "high_risk_review_failed"
    review = decision.raw_response["high_risk_review"]
    assert review["status"] == "error_blocked"
    assert review["approved"] is False
    assert review["error_code"] == "reviewer_call_failed"


@pytest.mark.asyncio
async def test_quality_observation_reviewer_rejection_remains_blocking(
    high_risk_settings: None,
) -> None:
    captured: dict[str, Any] = {}

    class ReviewerRejects:
        async def review_trade(self, prompt: dict[str, Any], **_kwargs: Any) -> Any:
            captured.update(prompt)
            return type(
                "Review",
                (),
                {
                    "approved": False,
                    "confidence": 0.92,
                    "reason": "稳健下界仍为负，建议继续观察",
                    "attempts": [],
                },
            )()

    decision = _v10_quality_observation_decision()
    result = await EntryHighRiskReviewGatePolicy(reviewer=ReviewerRejects()).evaluate(
        decision,
        "paper",
        [],
    )

    assert result is not None and result.passed is False
    assert result.blocker == "high_risk_review_rejected"
    assert captured["opportunity_score"]["expected_net_return_pct"] == 0.0241367
    review = decision.raw_response["high_risk_review"]
    assert review["status"] == "rejected"
    assert review["approved"] is False
    assert review["confidence"] == 0.92


@pytest.mark.asyncio
async def test_tampered_quality_observation_reviewer_rejection_remains_blocking(
    high_risk_settings: None,
) -> None:
    class ReviewerRejects:
        async def review_trade(self, *_args: Any, **_kwargs: Any) -> Any:
            return type(
                "Review",
                (),
                {
                    "approved": False,
                    "confidence": 0.92,
                    "reason": "合同无效",
                    "attempts": [],
                },
            )()

    decision = _v10_quality_observation_decision()
    decision.raw_response["normal_paper_trade"]["loss_probability"] = 0.1
    result = await EntryHighRiskReviewGatePolicy(reviewer=ReviewerRejects()).evaluate(
        decision,
        "paper",
        [],
    )

    assert result is not None and result.passed is False
    assert result.blocker == "high_risk_review_rejected"


@pytest.mark.asyncio
async def test_live_quality_observation_reviewer_rejection_remains_blocking(
    high_risk_settings: None,
) -> None:
    class ReviewerRejects:
        async def review_trade(self, *_args: Any, **_kwargs: Any) -> Any:
            return type(
                "Review",
                (),
                {
                    "approved": False,
                    "confidence": 0.92,
                    "reason": "实盘风险不通过",
                    "attempts": [],
                },
            )()

    decision = _v10_quality_observation_decision()
    result = await EntryHighRiskReviewGatePolicy(reviewer=ReviewerRejects()).evaluate(
        decision,
        "live",
        [],
    )

    assert result is not None and result.passed is False
    assert result.blocker == "high_risk_review_rejected"
