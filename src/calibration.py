"""少样本特征校准与证据核验（幻觉抑制核心模块）。"""
from __future__ import annotations

import math

from .graph import KnowledgeGraph, sigmoid


class FewShotCalibrator:
    """在少量标注样本上拟合温度缩放 T 与拒答阈值 theta。

    目标：最小化期望校准误差 ECE，同时控制“错误作答”（幻觉）比例。
    """

    def __init__(self):
        self.temperature = 1.0
        self.threshold = 0.55
        self.fitted = False
        self.fit_info: dict = {}

    def calibrate(self, raw_score: float) -> float:
        return sigmoid(raw_score / max(0.1, self.temperature))

    def fit(self, records: list[dict]) -> dict:
        """records: [{'raw': float, 'correct': bool}]，由 dev 集推理结果构造。"""
        if not records:
            self.fitted = True
            return {"n": 0, "temperature": self.temperature, "threshold": self.threshold}
        best = (1e9, 1.0, 0.55, 1.0)
        for T in [0.4, 0.6, 0.8, 1.0, 1.3, 1.8, 2.5]:
            probs = [self._sig(r["raw"] / T) for r in records]
            ece = self._ece(probs, [r["correct"] for r in records])
            for theta in [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
                wrong = right = 0
                for r, p in zip(records, probs):
                    if p >= theta:
                        if r["correct"]:
                            right += 1
                        else:
                            wrong += 1
                # 兼顾覆盖率与幻觉抑制：错答代价略高于漏答
                obj = ece - 0.45 * (right / len(records)) + 0.55 * (wrong / len(records))
                if obj < best[0]:
                    best = (obj, T, theta, ece)
        _, self.temperature, self.threshold, ece = best
        self.fitted = True
        self.fit_info = {
            "n": len(records),
            "temperature": self.temperature,
            "threshold": self.threshold,
            "ece_on_dev": round(ece, 4),
        }
        return self.fit_info

    @staticmethod
    def _sig(x: float) -> float:
        return sigmoid(max(-30.0, min(30.0, x)))

    @staticmethod
    def _ece(probs: list[float], labels: list[bool], bins: int = 10) -> float:
        ece = 0.0
        n = len(probs)
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
            if not idx:
                continue
            ece += len(idx) / n * abs(sum(probs[i] for i in idx) / len(idx) -
                                      sum(int(labels[i]) for i in idx) / len(idx))
        return ece


class EvidenceVerifier:
    """证据链核验：拒绝无完整路径、类型不匹配或低置信度答案。"""

    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg

    def parse_relations(self, question: str, lang: str) -> list[str]:
        """最长匹配 + 掩码消歧，按问句语义顺序解析关系链（仅依赖问句文本）。

        中文/低资源语言按从左至右顺序；英文 “What is the A of B of C?” 的推理
        起点是 C，因此关系顺序与短语顺序相反。
        """
        low = question.lower()
        spans = []
        for rel, kws in self.kg.relation_keywords().items():
            for kw in kws:
                k = kw.lower()
                start = 0
                while True:
                    pos = low.find(k, start)
                    if pos < 0:
                        break
                    spans.append((pos, pos + len(k), rel))
                    start = pos + 1
        spans.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
        used: list[tuple[int, int]] = []
        hits: list[tuple[int, str]] = []
        seen = set()
        for a, b, rel in spans:
            if any(not (b <= ua or a >= ub) for ua, ub in used):
                continue
            used.append((a, b))
            if rel not in seen:
                seen.add(rel)
                hits.append((a, rel))
        hits.sort(key=lambda x: x[0])
        seq = [rel for _, rel in hits]
        return list(reversed(seq)) if lang == "en" else seq

    def expected_hops(self, question: str, lang: str) -> int | None:
        seq = self.parse_relations(question, lang)
        return len(seq) if seq else None

    def verify(self, path: list[dict], expected_hops: int | None,
               removed: set[str] | None = None) -> tuple[bool, str]:
        removed = removed or set()
        if not path:
            return False, "未找到任何证据路径"
        if expected_hops and len(path) != expected_hops:
            return False, f"证据链长度不足（需要 {expected_hops} 跳，仅得到 {len(path)} 跳）"
        first = path[0]
        cur = first["obj"] if first.get("direction", 1) == -1 else first["subj"]
        for step in path:
            if step["edge_id"] in removed:
                return False, "证据边在查询视图中不存在"
            e = self.kg.edges.get(step["edge_id"])
            if e is None or e["rel"] != step["rel"] or e["subj"] != step["subj"] or e["obj"] != step["obj"]:
                return False, "证据边与知识图谱不一致"
            direction = step.get("direction", 1)
            if direction == 1:
                if step["subj"] != cur:
                    return False, "证据链不连续"
                cur = step["obj"]
            else:
                if step["obj"] != cur:
                    return False, "证据链不连续"
                cur = step["subj"]
        return True, "证据链连续且在图谱中可验证"
