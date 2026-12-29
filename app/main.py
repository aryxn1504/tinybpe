"""FastAPI server for TinyBPE Rust + Python Byte-Pair Encoding tokenizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .bpe import TinyBPETokenizer

FRONTEND_PATH = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

CORPUS = (
    "def hybrid_rag_search(query, bm25_index, vector_index, top_k=10):\n"
    "    scores = reciprocal_rank_fusion(bm25_index.query(query), vector_index.search(query))\n"
    "    return rerank_with_citations(scores[:top_k])\n"
    "async def verify_hmac_webhook(payload, signature, secret):\n"
    "    return hmac.compare_digest(sha256(secret, payload), signature)\n"
) * 14

app = FastAPI(
    title="TinyBPE — Rust cdylib + Python BPE Tokenizer",
    description="Byte-Pair Encoding (BPE) trainer and encoder with native Rust cdylib acceleration via ctypes and exact token-ID parity benchmarking.",
    version="1.0.0",
)

tok = TinyBPETokenizer()
tok.train(CORPUS, vocab_size=340)


class EncodeRequest(BaseModel):
    text: str


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return HTMLResponse("<h1>TinyBPE API running. Visit /docs</h1>")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "rust_cdylib": tok.rust_available,
        "vocab_size": len(tok.vocab),
        "merges": len(tok.merges),
    }


@app.post("/api/encode")
def encode_text(req: EncodeRequest) -> dict[str, Any]:
    py_ids = tok.encode_python(req.text)
    rs_ids = tok.encode_rust(req.text)
    decoded = tok.decode(rs_ids)
    byte_len = len(req.text.encode("utf-8"))
    return {
        "bytes": byte_len,
        "token_count": len(rs_ids),
        "compression_ratio": round(byte_len / max(1, len(rs_ids)), 2),
        "parity_exact": py_ids == rs_ids,
        "lossless_roundtrip": decoded == req.text,
        "rust_used": tok.rust_available,
        "tokens": tok.token_pieces(rs_ids),
    }


@app.post("/api/benchmark")
def run_benchmark() -> dict[str, Any]:
    return tok.benchmark(CORPUS[:360], repeat=80)
