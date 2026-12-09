from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..ops import DEVICE
from ..stats import Certifier

@dataclass
class MemoryRun:
    scores: np.ndarray  # điểm thô kiểu OODD: -(s0 - aff), lớn = lạ
    pvals: np.ndarray | None = None  # p kênh bộ nhớ, hiệu chuẩn trên C (khi có calib)
    mem_cal: list = field(default_factory=list)  # (s, e, thống kê bộ nhớ của C) cho batch có bộ nhớ
    trace: list = field(default_factory=list)  # (s, chỉ số mẫu trong bộ nhớ) cho batch có bộ nhớ, để đo DCR
    cdm_sizes: list = field(default_factory=list)  # cỡ CDM ở mỗi batch
    certified: int = 0
    evicted: int = 0

    def activity(self, batch: int) -> dict:
        n = len(self.scores)
        scored = sum(min(n, s + batch) - s for s, _ in self.trace)
        return {"cdm_mean": float(np.mean(self.cdm_sizes)), "coverage": scored / n,
                "certified": self.certified, "evicted": self.evicted}

@torch.inference_mode()
def run_memory(x, base, *, batch=128, capacity=512, k_mem=5, ttl=None, certifier: Certifier | None = None,
               queue_in_memory=True, calib=None) -> MemoryRun:
    n = len(x)
    xt = torch.as_tensor(x, device=DEVICE)
    queue, cdm = np.empty(0, np.int64), []
    run = MemoryRun(np.empty(n, np.float32))
    if calib is not None:
        cal_x, cal_b = torch.as_tensor(calib[0], device=DEVICE), np.asarray(calib[1], np.float32)
        cal_sorted = np.sort(-cal_b)
        run.pvals = np.empty(n, np.float64)
    prev = None  # (mem, mem_x, t_cal, ref): bộ nhớ không đổi giữa hai batch thì không tính lại C x bộ nhớ (B nhỏ)
    for s in range(0, n, batch):
        e = min(n, s + batch)
        if ttl is not None:
            expired = queue[(s - queue) >= ttl]
            if len(expired):
                ok = certifier(expired) if certifier is not None else np.zeros(len(expired), bool)
                cdm.extend(int(j) for j in expired[ok])
                cdm = cdm[-capacity:]  # FIFO: bỏ mẫu cũ nhất
                run.certified += int(ok.sum())
                run.evicted += int((~ok).sum())
                queue = queue[(s - queue) < ttl]
        run.cdm_sizes.append(len(cdm))
        cand = np.concatenate((queue, np.arange(s, e)))
        keep = min(capacity, len(cand))
        # Thứ tự trong hàng chờ quyết định mẫu nào còn trong CDM sau khi cắt: giữ đúng argpartition.
        queue = cand[np.argpartition(base[cand], keep - 1)[:keep]]
        active = np.asarray(cdm, np.int64)
        mem =np.unique(np.concatenate((queue, active))) if queue_in_memory else np.unique(active)
        if len(mem) == 0:
            run.scores[s:e] = -base[s:e]
            if calib is not None:
                run.pvals[s:e] = (1 + len(cal_sorted) - np.searchsorted(cal_sorted, -base[s:e], side="left")) / (len(cal_sorted) + 1)
            continue
        k = min(k_mem, len(mem))
        if prev is None or not np.array_equal(prev[0], mem):
            prev = (mem, xt[mem], None, None)
        mem_x = prev[1]
        sims = xt[s:e] @ mem_x.T
        aff = sims.topk(k, dim=1).values[:, -1].cpu().numpy()
        run.scores[s:e] = -(base[s:e] - aff)
        run.trace.append((s, mem.copy()))
        if calib is None:
            continue
        # Thống kê của mẫu luồng bỏ tự-khớp để hoán đổi được với C (C không bao giờ nằm trong bộ nhớ).
        own = torch.as_tensor(mem[None, :] == np.arange(s, e)[:, None], device=DEVICE)
        aff_ex = torch.where(own, torch.tensor(-4.0, device=DEVICE), sims).topk(k, dim=1).values[:, -1].cpu().numpy()
        if prev[2] is None:
            aff_c = (cal_x @ mem_x.T).topk(k, dim=1).values[:, -1].cpu().numpy()
            t_cal = -(cal_b - aff_c)
            prev = (*prev[:2], t_cal, np.sort(t_cal))
        t_test, t_cal, ref = -(base[s:e] - aff_ex), prev[2], prev[3]
        run.mem_cal.append((s, e, t_cal))  # cùng một mảng khi bộ nhớ không đổi: conformal_combine dựa vào đó để không tính lại
        run.pvals[s:e] = (1 + len(ref) - np.searchsorted(ref, t_test, side="left")) / (len(ref) + 1)
    return run
