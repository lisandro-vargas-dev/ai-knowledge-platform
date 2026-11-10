from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    """Verify that GET /health returns HTTP 200 with {'status': 'ok'}."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_cors_headers_for_allowed_origin():
    """Verify that requests from allowed origins receive proper CORS headers."""
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_preflight_allows_patch_and_delete():
    """Verify CORS preflight allows PATCH and DELETE methods for workspace routes."""
    for method in ("PATCH", "DELETE"):
        response = client.options(
            "/workspaces/00000000-0000-0000-0000-000000000000",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": method,
            },
        )
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"
        allowed_methods = response.headers.get("access-control-allow-methods", "")
        assert method in allowed_methods


def test_cors_preflight_allows_sse_headers():
    """Verify CORS preflight allows Accept and Cache-Control headers for SSE streaming."""
    response = client.options(
        "/chat/completions",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type, accept, cache-control",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
    allowed_headers = response.headers.get("access-control-allow-headers", "").lower()
    assert "content-type" in allowed_headers
    assert "accept" in allowed_headers
    assert "cache-control" in allowed_headers
