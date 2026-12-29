"""端到端系统装配：检索 -> 混合推理 -> 证据核验 -> 少样本校准 -> 作答/拒答。"""
from __future__ import annotations

from dataclasses import dataclass

from .calibration import EvidenceVerifier, FewShotCalibrator
from .graph import KnowledgeGraph
from .reasoning import (AStarPathFinder, GeneticPathOptimizer, LLMGuidance,
                        MCTSReasoner, ReasoningResult, _end_dict, _start_dict)
from .retrieval import BM25Retriever, HybridRetriever


@dataclass
class SystemConfig:
    use_contrastive: bool = True
    use_mcts: bool = True
    use_ga: bool = True
    use_calibration: bool = True
    use_verifier: bool = True
    use_llm_guide: bool = False
    name: str = "Full-Hybrid"


class ReasoningSystem:
    def __init__(self, kg: KnowledgeGraph, cfg: SystemConfig | None = None):
        self.kg = kg
        self.cfg = cfg or SystemConfig()
        self.bm25 = BM25Retriever(kg)
        self.hybrid = HybridRetriever(kg)
        self.verifier = EvidenceVerifier(kg)
        self.calibrator = FewShotCalibrator()
        self.guide = LLMGuidance(kg) if self.cfg.use_llm_guide else None
        self.astar = AStarPathFinder(kg, self.guide or LLMGuidance(kg))
        self.mcts = MCTSReasoner(kg, self.guide or LLMGuidance(kg))
        self.ga = GeneticPathOptimizer(kg, self.guide or LLMGuidance(kg))

    def fit(self, few_shot: list[dict], dev: list[dict]) -> dict:
        info = {"retrieval": {}, "calibration": {}}
        if self.cfg.use_contrastive:
            info["retrieval"] = self.hybrid.fit(few_shot, dev)
        else:
            info["retrieval"] = {"alpha": 1.0, "alpha_bm25": True}
        if self.cfg.use_calibration:
            records = []
            for s in dev:
                if not s["answerable"]:
                    continue
                r = self.answer(s["question"], s["lang"], set(s.get("removed_edges", [])),
                                disable_calibration=True)
                records.append({"raw": r.raw_score, "correct": r.answer == s["answer"]})
                # 构造“证据断链”校准样本：模拟缺失最后一条证据边
                if s.get("gold_path"):
                    removed = set(s.get("removed_edges", [])) | {s["gold_path"][-1]["edge_id"]}
                    rb = self.answer(s["question"], s["lang"], removed, disable_calibration=True)
                    records.append({"raw": rb.raw_score, "correct": False})
            info["calibration"] = self.calibrator.fit(records)
        return info

    def _valid_path(self, path: list[dict]) -> bool:
        """候选路径入池前校验边一致性与遍历连续性。"""
        cur = _start_dict(path[0])
        for s in path:
            e = self.kg.edges.get(s["edge_id"])
            if e is None or e["rel"] != s["rel"] or e["subj"] != s["subj"] or e["obj"] != s["obj"]:
                return False
            if _start_dict(s) != cur:
                return False
            cur = _end_dict(s)
        return True

    def _seeds(self, question: str, lang: str, removed: set[str]) -> list[tuple[str, float]]:
        if self.cfg.use_contrastive:
            top = self.hybrid.retrieve(question, lang, k=5, removed=removed)
            bm = self.bm25.top_k(question, k=25, removed=removed)
            mx = bm[0][1] if bm else 1.0
            bmap = {e: s / max(mx, 1e-9) for e, s in bm}
            return [(e, 0.5 * (1 - i / 5) + 0.5 * bmap.get(e, 0.0)) for i, e in enumerate(top)]
        bm = self.bm25.top_k(question, k=5, removed=removed)
        mx = bm[0][1] if bm else 1.0
        return [(e, s / max(mx, 1e-9)) for e, s in bm]

    def answer(self, question: str, lang: str = "zh", removed_edges: set[str] | None = None,
               disable_calibration: bool = False) -> ReasoningResult:
        removed = set(removed_edges or [])
        trace = []
        rel_hint = self.verifier.parse_relations(question, lang)
        expected_hops = len(rel_hint) if rel_hint else None
        trace.append(f"问句解析：语言={lang}，关系链={rel_hint or '未知'}")
        hop_limit = expected_hops or 3
        seeds = self._seeds(question, lang, removed)
        trace.append("种子实体召回：" + ", ".join(
            f"{self.kg.name(e, lang)}({s:.2f})" for e, s in seeds[:3]))

        guide = self.guide or LLMGuidance(self.kg)
        candidates = self.astar.search(question, seeds, hop_limit, removed, rel_hint)
        trace.append(f"A* 生成候选路径 {len(candidates)} 条")
        if self.cfg.use_mcts:
            mcts_paths = self.mcts.search(question, seeds, hop_limit, removed, rel_hint)
            candidates.extend(mcts_paths)
            trace.append(f"MCTS 补充候选路径 {len(mcts_paths)} 条")
        if self.cfg.use_ga and candidates:
            candidates = self.ga.optimize(question, candidates, seeds, hop_limit, removed, rel_hint)
            trace.append(f"遗传算法优化后保留 {len(candidates)} 条路径")

        seed_map = dict(seeds)
        scored = []
        seen = set()
        for p in candidates:
            if not p or not self._valid_path(p):
                continue
            key = tuple((s["subj"], s["rel"], s["obj"]) for s in p)
            if key in seen:
                continue
            seen.add(key)
            sc = guide.path_score(question, p, seed_map.get(_start_dict(p[0]), 0.5), rel_hint)
            if expected_hops and len(p) != expected_hops:
                sc -= 0.35 * abs(expected_hops - len(p))
            scored.append((sc, p))
        scored.sort(key=lambda x: -x[0])

        if not scored:
            return ReasoningResult(question, None, None, -3.0, 0.0, True,
                                   "未检索到可用种子实体或证据路径", [], [], trace)

        raw, best = scored[0]
        answer_entity = _end_dict(best[-1])
        # 原始置信度 logit：由证据链的关系语义对齐比例 + 边置信度构成
        rel_match = sum(1.0 if (not rel_hint or i >= len(rel_hint) or s["rel"] == rel_hint[i])
                        else 0.05 for i, s in enumerate(best)) / max(1, len(best))
        mean_conf = sum(self.kg.edges[s["edge_id"]]["conf"] for s in best) / max(1, len(best))
        raw_score = 6.0 * (rel_match - 0.55) + 1.5 * (mean_conf - 0.85)
        if expected_hops and len(best) != expected_hops:
            raw_score -= 2.0 * abs(expected_hops - len(best))
        ok, vreason = (True, "证据核验通过")
        if self.cfg.use_verifier:
            ok, vreason = self.verifier.verify(best, expected_hops, removed)
            if not ok:
                raw_score = min(raw_score, -1.0)
        trace.append("证据核验：" + vreason)

        use_cal = self.cfg.use_calibration and not disable_calibration
        conf = self.calibrator.calibrate(raw_score) if use_cal else max(0.0, min(1.0, raw))
        abstain = False
        reason = vreason
        if not ok:
            abstain = True
            reason = "证据不足：" + vreason
        elif use_cal and conf < self.calibrator.threshold:
            abstain = True
            reason = f"校准置信度 {conf:.3f} 低于阈值 {self.calibrator.threshold:.3f}，主动拒答"
        else:
            reason = f"证据链完整，校准置信度 {conf:.3f}"

        top_paths = [p for _, p in scored[:3]]
        cands = []
        for p in top_paths:
            ent = _end_dict(p[-1])
            if ent not in cands:
                cands.append(ent)
        return ReasoningResult(
            question=question,
            answer=None if abstain else answer_entity,
            answer_text=None if abstain else self.kg.name(answer_entity, "zh"),
            raw_score=raw_score,
            confidence=conf,
            abstain=abstain,
            reason=reason,
            paths=top_paths,
            candidates=cands,
            trace=trace,
        )
