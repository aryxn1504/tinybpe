# TinyBPE — Native Rust `cdylib` + Python Byte-Pair Encoding Tokenizer

A **Rust (`cdylib` via `ctypes`) + Python + FastAPI** Byte-Pair Encoding (BPE) tokenizer trainer and encoder with **lossless UTF-8 round-trip**, **100% token-ID parity verification**, and live **Rust vs. Pure Python** throughput benchmarking.

```bash
cd rust_core && cargo build --release && cd ..
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8012
pytest -v
```
