"""API layer tests via fastapi.testclient (context-manager form runs lifespan)."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMError
from app.main import create_app
from app.pipeline import PromptOptimizer

from tests.conftest import FakeLLM


def make_client(llm: FakeLLM, settings: Settings | None = None) -> TestClient:
    app = create_app(optimizer=PromptOptimizer(llm, settings or Settings()))
    return TestClient(app)


def test_optimize_200_shape():
    with make_client(FakeLLM()) as client:
        resp = client.post(
            "/optimize",
            json={
                "use_case": "Summarize legal contracts into risk bullet points",
                "existing_prompt": "Summarize this contract.",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["optimized_prompt"]
    assert len(body["techniques"]) == 8
    assert "approved" in body["critic"]
    assert "checks" in body["critic"]
    assert resp.headers["cache-control"] == "no-store"


def test_optimize_missing_use_case_422():
    with make_client(FakeLLM()) as client:
        resp = client.post("/optimize", json={"existing_prompt": "x"})
    assert resp.status_code == 422


def test_llm_error_maps_to_502():
    with make_client(FakeLLM(error=LLMError("upstream exploded"))) as client:
        resp = client.post("/optimize", json={"use_case": "anything at all"})
    assert resp.status_code == 502


def test_clarify_endpoint():
    with make_client(FakeLLM(needs_clarification=True)) as client:
        resp = client.post("/clarify", json={"use_case": "Summarize emails"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["needs_clarification"] is True
    assert len(body["questions"]) == 3


def test_test_prompt_endpoint():
    with make_client(FakeLLM()) as client:
        resp = client.post(
            "/test-prompt",
            json={
                "prompt": "Summarize {{DOC}}",
                "variables": {"DOC": "Hello world"},
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["rendered_prompt"] == "Summarize Hello world"
    assert body["output"] == "fake live gemini output"
    assert body["model"] == "gemini-helium"


def test_rate_limiting_returns_429():
    settings = Settings(rate_limit_rpm=2)
    with make_client(FakeLLM(), settings=settings) as client:
        assert client.post("/clarify", json={"use_case": "a"}).status_code == 200
        assert client.post("/clarify", json={"use_case": "b"}).status_code == 200
        third = client.post("/clarify", json={"use_case": "c"})
    assert third.status_code == 429


def test_security_headers_and_static_assets():
    with make_client(FakeLLM()) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/html")
        assert "Prompt Optimizer" in resp.text
        assert "script-src 'self'" in resp.headers["content-security-policy"]
        assert "unsafe-inline" not in resp.headers["content-security-policy"]
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["x-frame-options"] == "DENY"
        assert resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"

        for asset in ("/static/app.js", "/static/styles.css", "/static/theme.js"):
            r = client.get(asset)
            assert r.status_code == 200


def test_health():
    with make_client(FakeLLM()) as client:
        resp = client.get("/health")
    assert resp.status_code == 200


def test_healthz_alias_still_served():
    with make_client(FakeLLM()) as client:
        resp = client.get("/healthz")
    assert resp.status_code == 200


def test_index_serves_web_ui():
    with make_client(FakeLLM()) as client:
        resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "Prompt Optimizer" in resp.text
