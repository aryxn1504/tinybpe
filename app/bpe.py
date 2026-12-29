"""Byte-Pair Encoding (BPE) trainer, pure-Python encoder, and native Rust cdylib accelerator."""

from __future__ import annotations

import ctypes
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Any

RUST_TARGET_DIR = Path(__file__).resolve().parent.parent / "rust_core" / "target" / "release"


def _find_rust_lib() -> Path | None:
    sys_name = platform.system().lower()
    candidates = (
        ["tinybpe_core.dll"]
        if sys_name == "windows"
        else ["libtinybpe_core.dylib"]
        if sys_name == "darwin"
        else ["libtinybpe_core.so"]
    )
    for name in candidates:
        p = RUST_TARGET_DIR / name
        if p.exists():
            return p
    return None


class TinyBPETokenizer:
    def __init__(self) -> None:
        # Base 256 byte vocab: id -> bytes
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # Ordered merges: (left_id, right_id, new_id)
        self.merges: list[tuple[int, int, int]] = []
        self._merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        self._rust_fn = self._load_rust_fn()

    @staticmethod
    def _load_rust_fn():
        lib_path = _find_rust_lib()
        if not lib_path:
            return None
        lib = ctypes.CDLL(str(lib_path))
        fn = lib.tinybpe_encode
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_size_t
        return fn

    @property
    def rust_available(self) -> bool:
        return self._rust_fn is not None

    def train(self, text: str, vocab_size: int = 340) -> None:
        ids = list(text.encode("utf-8"))
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []
        self._merge_ranks = {}

        num_merges = max(0, vocab_size - 256)
        for m_idx in range(num_merges):
            if len(ids) < 2:
                break
            pairs = Counter(zip(ids, ids[1:]))
            if not pairs:
                break
            best_pair, count = pairs.most_common(1)[0]
            if count < 2:
                break
            new_id = 256 + m_idx
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.merges.append((best_pair[0], best_pair[1], new_id))
            self._merge_ranks[best_pair] = (m_idx, new_id)

            merged: list[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged

    def encode_python(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        if len(ids) < 2 or not self._merge_ranks:
            return ids
        while len(ids) >= 2:
            best_rank = 10**9
            best_pair = None
            best_new = -1
            for a, b in zip(ids, ids[1:]):
                hit = self._merge_ranks.get((a, b))
                if hit and hit[0] < best_rank:
                    best_rank, best_new = hit
                    best_pair = (a, b)
            if best_pair is None:
                break
            out: list[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    out.append(best_new)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode_rust(self, text: str) -> list[int]:
        if self._rust_fn is None:
            return self.encode_python(text)
        raw = text.encode("utf-8")
        if not raw:
            return []
        in_arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        flat_merges = [v for triple in self.merges for v in triple]
        m_arr = (ctypes.c_uint32 * max(1, len(flat_merges)))(*flat_merges) if flat_merges else (ctypes.c_uint32 * 1)(0)
        out_arr = (ctypes.c_uint32 * len(raw))()
        n = self._rust_fn(in_arr, len(raw), m_arr, len(self.merges), out_arr, len(raw))
        return [int(out_arr[i]) for i in range(n)]

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def token_pieces(self, ids: list[int]) -> list[dict[str, Any]]:
        return [
            {"id": tid, "text": self.vocab[tid].decode("utf-8", errors="replace")}
            for tid in ids
        ]

    def benchmark(self, sample_text: str, repeat: int = 80) -> dict[str, Any]:
        payload = (sample_text + "\n") * repeat
        byte_len = len(payload.encode("utf-8"))

        t0 = time.perf_counter()
        py_ids = self.encode_python(payload)
        py_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        rs_ids = self.encode_rust(payload)
        rs_ms = (time.perf_counter() - t1) * 1000.0

        parity = py_ids == rs_ids
        mb = byte_len / (1024.0 * 1024.0)
        return {
            "bytes": byte_len,
            "vocab_size": len(self.vocab),
            "merges": len(self.merges),
            "token_count": len(py_ids),
            "parity_exact": parity,
            "rust_available": self.rust_available,
            "python_ms": round(py_ms, 2),
            "python_mb_s": round(mb / max(py_ms / 1000.0, 1e-6), 3),
            "rust_ms": round(rs_ms, 2),
            "rust_mb_s": round(mb / max(rs_ms / 1000.0, 1e-6), 3),
            "speedup_x": round(py_ms / max(rs_ms, 1e-4), 2),
        }
