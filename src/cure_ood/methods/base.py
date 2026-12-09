from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..data.benchmark import Benchmark, Stream
from ..stats import id_threshold

REGISTRY: dict[str, type[Method]] = {}

@dataclass
class Output:
    scores: np.ndarray  # điểm OOD, lớn = lạ
    memory: list | None = None  # (đầu batch, chỉ số mẫu trong bộ nhớ dùng để chấm) cho DCR; None = không có bộ nhớ
    pvalues: np.ndarray | None = None  # p conformal cuối (hiệu chuẩn trên C); None = phương pháp không cho p
    memory_stats: dict | None = None  # thống kê hoạt động CDM của luồng (MemoryRun.activity)

    @classmethod
    def concat(cls, outs: list[Output], memory_stats: dict | None = None) -> Output:
        pv = None if any(o.pvalues is None for o in outs) else np.concatenate([o.pvalues for o in outs])
        mem = None if all(o.memory is None for o in outs) else [m for o in outs for m in o.memory or []]
        return cls(np.concatenate([o.scores for o in outs]), mem, pv, memory_stats)

    def decide(self, alpha: float) -> np.ndarray:
        if self.pvalues is None:
            raise ValueError("Phương pháp này không trả p-value")
        return self.pvalues <= alpha

class Method:
    requires_logits: ClassVar[bool] = False

    def supports(self, bench: Benchmark) -> str | None:
        return "benchmark không có logit" if self.requires_logits and not bench.has_logits else None

    def fit(self, bench: Benchmark) -> Method:
        self.bench = bench
        return self

    def score(self, stream: Stream) -> Output:
        raise NotImplementedError

    def session(self, domain: str | None = None) -> Session:
        raise NotImplementedError(f"{self.name}: chưa có phiên trực tuyến, dùng score()")

class Session:
    def __init__(self):
        self.t = 0  # số mẫu đã nhận = chỉ số trong luồng của mẫu đầu batch kế tiếp

    def step(self, feats: np.ndarray, logits: np.ndarray | None = None) -> Output:
        raise NotImplementedError

    def activity(self) -> dict | None:
        return None

def has_session(method: Method) -> bool:
    return type(method).session is not Method.session

def run_session(method: Method, stream: Stream, batch: int, wrap=None) -> Output:
    sess = method.session(stream.domain)
    step = wrap(sess.step) if wrap else sess.step
    z = stream.logits if method.requires_logits else None
    outs = [step(stream.feats[s:s + batch], None if z is None else z[s:s + batch]) for s in range(0, len(stream), batch)]
    return Output.concat(outs, sess.activity())

def register(name: str):
    def deco(cls):
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return deco

def build(name: str, **params) -> Method:
    from . import cure, static, testtime  # noqa: F401  (đăng ký các phương pháp)
    if name not in REGISTRY:
        raise KeyError(f"Phương pháp '{name}' chưa đăng ký. Có: {sorted(REGISTRY)}")
    return REGISTRY[name](**params)

@dataclass
class KnnContext:
    b: np.ndarray  # s0 của luồng: cosine tới láng giềng thứ K trong G (lớn = quen)
    cb: np.ndarray  # s0 của tập hiệu chuẩn C
    passes: np.ndarray  # mẫu qua sàng lọc: s0 ≤ τ
    shadow: np.ndarray  # tập đối chứng S = {c ∈ C: s0(c) ≤ τ}

def knn_reference(bench: Benchmark, q: float = 0.2):
    cb = bench.knn(bench.C)
    tau = id_threshold(cb, q)
    return cb, tau, bench.C[cb <= tau]

def knn_context(stream: Stream, q: float = 0.2) -> KnnContext:
    key = ("knn", q)
    if key not in stream.cache:
        B = stream.bench
        b = B.knn(stream.x)
        cb, tau, shadow = knn_reference(B, q)
        stream.cache[key] = KnnContext(b, cb, b <= tau, shadow)
    return stream.cache[key]
