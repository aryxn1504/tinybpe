"""Tests for TinyBPE training, lossless UTF-8 roundtrip, Rust vs Python parity, and API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import CORPUS, app, tok


def test_bpe_lossless_roundtrip_and_rust_parity():
    assert tok.rust_available is True
    sample = "async def verify_hmac_webhook(payload, signature): return True 🚀"
    py_ids = tok.encode_python(sample)
    rs_ids = tok.encode_rust(sample)
    assert py_ids == rs_ids
    assert tok.decode(rs_ids) == sample

    b = tok.benchmark(CORPUS[:300], repeat=40)
    assert b["parity_exact"] is True
    assert b["speedup_x"] > 1.0


def test_fastapi_endpoints():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["rust_cdylib"] is True
        r = client.post("/api/encode", json={"text": "def hybrid_rag_search(query): pass"})
        assert r.status_code == 200
        assert r.json()["parity_exact"] is True
        assert r.json()["lossless_roundtrip"] is True
