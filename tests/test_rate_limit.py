"""Rate-limit tests: honest Retry-After, bounded state, proxy IP.

The limiter used to answer every 429 with a flat ``Retry-After: 60`` and
kept one ``_rate_hits`` entry per IP ever seen (only the current IP was
ever filtered). These tests pin the real seconds-until-the-window-opens
math (with an injected clock), stale-IP pruning, per-IP isolation, and
the end-to-end 429 (health stays unlimited).
"""

import pytest

import main
from tests.conftest import make_client


@pytest.fixture(autouse=True)
def clean_limiter(monkeypatch):
    main._rate_hits.clear()
    main._order_rate_hits.clear()
    monkeypatch.setattr(main.settings, "rate_limit_per_minute", 3)
    yield
    main._rate_hits.clear()
    main._order_rate_hits.clear()


def test_allows_up_to_limit_then_blocks():
    assert main._check_rate_limit("1.1.1.1", now=100.0) is None
    assert main._check_rate_limit("1.1.1.1", now=101.0) is None
    assert main._check_rate_limit("1.1.1.1", now=102.0) is None
    assert main._check_rate_limit("1.1.1.1", now=103.0) is not None


def test_retry_after_is_seconds_until_oldest_hit_expires():
    for t in (100.0, 110.0, 120.0):
        assert main._check_rate_limit("1.1.1.1", now=t) is None
    # Oldest hit (100) leaves the 60s window at 160; at 150.2 the real
    # wait is 9.8s -> ceil 10, not a flat 60.
    assert main._check_rate_limit("1.1.1.1", now=150.2) == 10
    # Just before expiry the wait floors at 1, never 0.
    assert main._check_rate_limit("1.1.1.1", now=159.9) == 1


def test_window_slides_and_stale_ips_are_pruned():
    for t in (100.0, 101.0, 102.0):
        main._check_rate_limit("1.1.1.1", now=t)
    main._check_rate_limit("2.2.2.2", now=100.0)
    # At 163 every 1.1.1.1 hit is outside the window: allowed again, and
    # 2.2.2.2 (idle since 100) is pruned instead of lingering forever.
    assert main._check_rate_limit("1.1.1.1", now=163.0) is None
    assert "2.2.2.2" not in main._rate_hits
    assert main._rate_hits["1.1.1.1"] == [163.0]


def test_limit_is_per_ip():
    for t in (100.0, 101.0, 102.0):
        main._check_rate_limit("1.1.1.1", now=t)
    assert main._check_rate_limit("1.1.1.1", now=103.0) is not None
    assert main._check_rate_limit("2.2.2.2", now=103.0) is None


def test_chat_429_carries_retry_after_and_health_is_unlimited(monkeypatch):
    client, _ = make_client(monkeypatch)
    for _ in range(3):
        resp = client.post("/chat", json={"question": "Where is my order #1001?"})
        assert resp.status_code == 200
    resp = client.post("/chat", json={"question": "Where is my order #1001?"})
    assert resp.status_code == 429
    retry_after = int(resp.headers["Retry-After"])
    assert 1 <= retry_after <= 60
    assert f"{retry_after} seconds" in resp.json()["detail"]
    # The limiter guards chat only; health checks never 429.
    for _ in range(5):
        assert client.get("/health").status_code == 200


def test_forwarded_for_ignored_by_default(monkeypatch):
    # Directly exposed, X-Forwarded-For is client-supplied text:
    # varying it must not mint a fresh bucket per request.
    monkeypatch.setattr(main.settings, "trust_proxy_headers", False)
    client, _ = make_client(monkeypatch)
    for i in range(3):
        resp = client.post(
            "/chat",
            json={"question": "Where is my order #1001?"},
            headers={"X-Forwarded-For": f"10.0.0.{i}"},
        )
        assert resp.status_code == 200
    resp = client.post(
        "/chat",
        json={"question": "Where is my order #1001?"},
        headers={"X-Forwarded-For": "10.0.0.99"},
    )
    assert resp.status_code == 429


def test_trusted_proxy_buckets_by_rightmost_forwarded_ip(monkeypatch):
    # Behind one proxy hop the TCP peer is the proxy, so without
    # this every customer shared one bucket. The rightmost entry is
    # the address the proxy saw; a spoofed prefix left of it is
    # ignored, and a different real client is unaffected.
    monkeypatch.setattr(main.settings, "trust_proxy_headers", True)
    client, _ = make_client(monkeypatch)
    for i in range(3):
        resp = client.post(
            "/chat",
            json={"question": "Where is my order #1001?"},
            headers={"X-Forwarded-For": f"10.0.0.{i}, 203.0.113.7"},
        )
        assert resp.status_code == 200
    resp = client.post(
        "/chat",
        json={"question": "Where is my order #1001?"},
        headers={"X-Forwarded-For": "198.51.100.9, 203.0.113.7"},
    )
    assert resp.status_code == 429
    resp = client.post(
        "/chat",
        json={"question": "Where is my order #1001?"},
        headers={"X-Forwarded-For": "203.0.113.8"},
    )
    assert resp.status_code == 200


def test_trusted_proxy_malformed_forwarded_falls_back_to_peer(monkeypatch):
    # Garbage must not become its own bucket (that would be a fresh
    # allowance per distinct garbage string).
    monkeypatch.setattr(main.settings, "trust_proxy_headers", True)
    client, _ = make_client(monkeypatch)
    for i in range(3):
        resp = client.post(
            "/chat",
            json={"question": "Where is my order #1001?"},
            headers={"X-Forwarded-For": f"not-an-ip-{i}"},
        )
        assert resp.status_code == 200
    resp = client.post(
        "/chat",
        json={"question": "Where is my order #1001?"},
        headers={"X-Forwarded-For": "still-not-an-ip"},
    )
    assert resp.status_code == 429


def test_preflight_does_not_count_and_still_works_when_limited(monkeypatch):
    # The limiter wraps CORS and filtered by path only, so the
    # browser's OPTIONS preflight counted as a chat hit: every
    # widget message cost two hits, and once limited the preflight
    # got a CORS-less 429 the browser reports as a CORS error.
    client, _ = make_client(monkeypatch)
    preflight = {
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "POST",
    }
    for _ in range(5):
        resp = client.options("/chat", headers=preflight)
        assert resp.status_code == 200
        assert resp.headers["access-control-allow-origin"] == (
            "http://localhost:3000"
        )
    # The full bucket is still there for real chat work...
    for _ in range(3):
        resp = client.post("/chat", json={"question": "Where is my order #1001?"})
        assert resp.status_code == 200
    assert (
        client.post(
            "/chat", json={"question": "Where is my order #1001?"}
        ).status_code
        == 429
    )
    # ...and preflight still succeeds while limited, so the browser
    # lets the POST through to read the real 429 + Retry-After.
    resp = client.options("/chat/stream", headers=preflight)
    assert resp.status_code == 200
    assert "access-control-allow-origin" in resp.headers


def test_wrong_method_does_not_burn_quota(monkeypatch):
    # GET on a chat path 405s without reaching the LLM; it must not
    # consume the allowance real POSTs need.
    client, _ = make_client(monkeypatch)
    for _ in range(5):
        assert client.get("/chat").status_code == 405
        assert client.get("/chat/stream").status_code == 405
    for _ in range(3):
        resp = client.post("/chat", json={"question": "Where is my order #1001?"})
        assert resp.status_code == 200


def test_order_lookup_is_rate_limited(monkeypatch):
    # GET /orders/{id} is unauthenticated and ids are sequential:
    # unlimited, anyone walks 1001, 1002, ... harvesting status and
    # tracking. Nonexistent-id probes count too -- learning which
    # ids exist is the enumeration.
    client, _ = make_client(monkeypatch)
    assert client.get("/orders/1001").status_code == 200
    assert client.get("/orders/999999").status_code == 404
    assert client.get("/orders/not-an-id").status_code == 422
    resp = client.get("/orders/1002")
    assert resp.status_code == 429
    retry_after = int(resp.headers["Retry-After"])
    assert 1 <= retry_after <= 60
    assert f"{retry_after} seconds" in resp.json()["detail"]


def test_order_bucket_is_separate_from_chat(monkeypatch):
    # An enumeration probe must not lock the customer out of chat,
    # and chat traffic must not lock them out of their own order.
    client, _ = make_client(monkeypatch)
    for _ in range(3):
        assert client.get("/orders/1001").status_code == 200
    assert client.get("/orders/1001").status_code == 429
    for _ in range(3):
        resp = client.post("/chat", json={"question": "Where is my order #1001?"})
        assert resp.status_code == 200
    assert (
        client.post(
            "/chat", json={"question": "Where is my order #1001?"}
        ).status_code
        == 429
    )


def test_order_head_counts_but_preflight_and_wrong_method_are_free(monkeypatch):
    # HEAD runs the same lookup, so it is not a free probe; OPTIONS
    # preflight and wrong-method requests never reach the lookup
    # and must not burn the allowance.
    client, _ = make_client(monkeypatch)
    preflight = {
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "GET",
    }
    for _ in range(5):
        assert client.options("/orders/1001", headers=preflight).status_code == 200
        assert client.post("/orders/1001").status_code == 405
    for _ in range(3):
        assert client.head("/orders/1001").status_code == 200
    assert client.get("/orders/1001").status_code == 429
