"""混合多跳推理：A* / MCTS 路径搜索 + 遗传算法优化 + 大模型语义引导（可离线运行）。"""
from __future__ import annotations

import heapq
import json
import math
import random
import urllib.request
from dataclasses import dataclass, field

from config import (GA_GENERATIONS, GA_POP_SIZE, LLM_API_BASE, LLM_API_KEY,
                    LLM_MODEL, MAX_HOPS, MCTS_SIMULATIONS)
from .graph import KnowledgeGraph, word_tokens
from .calibration import EvidenceVerifier


@dataclass
class PathCandidate:
    subj: str
    rel: str
    obj: str
    conf: float
    edge_id: str
    direction: int = 1


@dataclass
class ReasoningResult:
    question: str
    answer: str | None
    answer_text: str | None
    raw_score: float
    confidence: float
    abstain: bool
    reason: str
    paths: list[list[dict]] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)


class SemanticGuide:
    """本地语义引导器：将问句关系词与图谱关系/实体类型对齐。"""

    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self._kw = kg.relation_keywords()
        self._match_cache: dict[str, dict[str, int]] = {}

    def _matches(self, question: str) -> dict[str, int]:
        if question in self._match_cache:
            return self._match_cache[question]
        low = question.lower()
        best: dict[str, int] = {}
        for rel, kws in self._kw.items():
            for kw in kws:
                k = kw.lower()
                if k in low:
                    best[rel] = max(best.get(rel, 0), len(k))
        self._match_cache[question] = best
        return best

    def relation_score(self, question: str, rel: str) -> float:
        m = self._matches(question)
        if rel not in m:
            return 0.0
        # 更长的关系短语具有更高判别力（如“任职机构”优先于“任职”）
        longest = max(m.values()) or 1
        return 0.55 + 0.45 * (m[rel] / longest)

    def target_type_bonus(self, question: str, entity: str) -> float:
        e = self.kg.entities.get(entity, {})
        return 0.05 if e.get("type") in ("Location", "Concept", "Organization") else 0.0

    def step_score(self, question: str, rel: str, target: str, conf: float,
                   step_index: int | None = None, rel_hint: list[str] | None = None) -> float:
        if rel_hint and step_index is not None and step_index < len(rel_hint):
            rs = 1.0 if rel == rel_hint[step_index] else 0.05
        else:
            rs = self.relation_score(question, rel)
        return 0.60 * rs + 0.30 * conf + self.target_type_bonus(question, target)

    def path_score(self, question: str, path: list[dict], seed_score: float = 0.5,
                   rel_hint: list[str] | None = None) -> float:
        if not path:
            return -3.0
        steps = [self.step_score(question, s["rel"], s["obj"], self.kg.edges[s["edge_id"]]["conf"],
                                 i, rel_hint) for i, s in enumerate(path)]
        return 0.20 * seed_score + sum(steps) / len(steps) + 0.05 * sum(steps)


class LLMGuidance(SemanticGuide):
    """可选的大模型语义引导：通过 OpenAI 兼容接口为候选关系打分；失败自动回退本地引导。"""

    def __init__(self, kg: KnowledgeGraph, api_base: str = LLM_API_BASE,
                 api_key: str = LLM_API_KEY, model: str = LLM_MODEL):
        super().__init__(kg)
        self.enabled = bool(api_base and api_key and model)
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.cache: dict[tuple[str, str], float] = {}

    def relation_score(self, question: str, rel: str) -> float:
        local = super().relation_score(question, rel)
        if not self.enabled:
            return local
        key = (question, rel)
        if key in self.cache:
            return max(local, self.cache[key])
        rels = list(self.kg.relations)
        prompt = (
            "你是知识图谱多跳推理的关系判别器。请判断下列问题最可能涉及哪些关系，"
            "返回 JSON 对象，键为关系名，值为 0~1 的相关度分数。\n"
            f"候选关系：{', '.join(rels)}\n问题：{question}\n仅输出 JSON。"
        )
        try:
            req = urllib.request.Request(
                f"{self.api_base}/chat/completions",
                data=json.dumps({"model": self.model, "temperature": 0,
                                 "messages": [{"role": "user", "content": prompt}]}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                content = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
            scores = json.loads(content.strip().strip("`"))
            for r, v in scores.items():
                if r in self.kg.relations:
                    self.cache[(question, r)] = max(0.0, min(1.0, float(v)))
            return max(local, self.cache.get(key, 0.0))
        except Exception:
            return local  # 离线/超时回退，保证系统可用性


def _make_candidate(cur: str, rel: str, direction: int, nxt: str,
                    conf: float, eid: str) -> PathCandidate:
    """按边的真实方向记录 subj/obj，保证证据边与图谱一致。"""
    subj, obj = (cur, nxt) if direction == 1 else (nxt, cur)
    return PathCandidate(subj, rel, obj, conf, eid, direction)


def _as_path_dicts(steps: list[PathCandidate]) -> list[dict]:
    return [{"subj": s.subj, "rel": s.rel, "obj": s.obj, "conf": s.conf,
             "edge_id": s.edge_id, "direction": s.direction} for s in steps]


def _start(s: PathCandidate) -> str:
    return s.subj if s.direction == 1 else s.obj


def _end(s: PathCandidate) -> str:
    return s.obj if s.direction == 1 else s.subj


def _start_dict(d: dict) -> str:
    return d["subj"] if d.get("direction", 1) == 1 else d["obj"]


def _end_dict(d: dict) -> str:
    return d["obj"] if d.get("direction", 1) == 1 else d["subj"]


class AStarPathFinder:
    def __init__(self, kg: KnowledgeGraph, guide: SemanticGuide, beam: int = 64):
        self.kg, self.guide, self.beam = kg, guide, beam

    def search(self, question: str, seeds: list[tuple[str, float]], expected_hops: int,
               removed: set[str] | None = None, rel_hint: list[str] | None = None) -> list[list[dict]]:
        removed = removed or set()
        heap: list[tuple[float, int, str, int, list[PathCandidate], float, frozenset[str]]] = []
        counter = 0
        for eid, sscore in seeds[:5]:
            heapq.heappush(heap, (-(0.20 * sscore), counter, eid, 0, [], sscore, frozenset([eid])))
            counter += 1
        found: list[tuple[float, list[dict]]] = []
        for _ in range(2400):
            if not heap:
                break
            neg_g, _, cur, depth, steps, sscore, visited = heapq.heappop(heap)
            g = -neg_g
            if depth >= min(expected_hops, MAX_HOPS):
                found.append((g, _as_path_dicts(steps)))
                continue
            if len(found) >= 30:
                break
            next_states = []
            for rel, direction, nxt, conf, eid in self.kg.neighbors(cur, removed):
                if nxt in visited:
                    continue  # 禁止回路，避免路径震荡
                step = self.guide.step_score(question, rel, nxt, conf, depth, rel_hint)
                if step < 0.12 and self.guide.relation_score(question, rel) <= 0:
                    continue  # 剪枝：与语义引导完全无关的边
                ns = steps + [_make_candidate(cur, rel, direction, nxt, conf, eid)]
                ng = g + step
                h = 0.12 * (expected_hops - depth - 1) + self.guide.target_type_bonus(question, nxt)
                next_states.append((-(ng + h), counter, nxt, depth + 1, ns, sscore,
                                    visited | {nxt}))
                counter += 1
            next_states.sort(key=lambda x: -x[0])
            for st in next_states[:self.beam // 2]:
                heapq.heappush(heap, st)
        found.sort(key=lambda x: -x[0])
        return [p for _, p in found[:12]]


class MCTSReasoner:
    """基于 UCT 的蒙特卡洛树搜索，用于补充 A* 的候选路径多样性。"""

    class Node:
        __slots__ = ("entity", "depth", "steps", "visits", "value", "children", "seed_score", "parent")

        def __init__(self, entity, depth, steps, seed_score, parent=None):
            self.entity, self.depth, self.steps = entity, depth, steps
            self.seed_score = seed_score
            self.visits, self.value, self.children, self.parent = 0, 0.0, [], parent

    def __init__(self, kg: KnowledgeGraph, guide: SemanticGuide,
                 simulations: int = MCTS_SIMULATIONS, seed: int = 7):
        self.kg, self.guide, self.simulations, self.rng = kg, guide, simulations, random.Random(seed)

    def _expandable(self, node, removed, expected_hops):
        return node.depth < min(expected_hops, MAX_HOPS)

    def _expand(self, node, question, removed, expected_hops, rel_hint):
        visited = {s.subj for s in node.steps} | {node.entity}
        cands = []
        for rel, direction, nxt, conf, eid in self.kg.neighbors(node.entity, removed):
            if nxt in visited:
                continue
            s = self.guide.step_score(question, rel, nxt, conf, node.depth, rel_hint)
            cands.append((s, _make_candidate(node.entity, rel, direction, nxt, conf, eid)))
        cands.sort(key=lambda x: -x[0])
        if not cands:
            return None
        # 保留语义得分最高的 6 条边
        for s, step in cands[:6]:
            node.children.append(self.Node(
                step.obj, node.depth + 1, node.steps + [step], node.seed_score, parent=node))
        return self.rng.choice(node.children[:min(3, len(node.children))])

    def _rollout(self, node, question, removed, expected_hops, rel_hint):
        cur, depth, steps = node.entity, node.depth, list(node.steps)
        visited = {s.subj for s in steps} | {cur}
        while depth < min(expected_hops, MAX_HOPS):
            cands = []
            for rel, direction, nxt, conf, eid in self.kg.neighbors(cur, removed):
                if nxt in visited:
                    continue
                s = self.guide.step_score(question, rel, nxt, conf, depth, rel_hint)
                cands.append((s, _make_candidate(cur, rel, direction, nxt, conf, eid)))
            if not cands:
                break
            cands.sort(key=lambda x: -x[0])
            pick = (cands[0][1] if self.rng.random() < 0.75
                    else self.rng.choice(cands[:min(3, len(cands))])[1])
            steps.append(pick)
            visited.add(pick.obj)
            cur, depth = pick.obj, depth + 1
        return self.guide.path_score(question, _as_path_dicts(steps), node.seed_score, rel_hint)

    def search(self, question: str, seeds: list[tuple[str, float]], expected_hops: int,
               removed: set[str] | None = None, rel_hint: list[str] | None = None) -> list[list[dict]]:
        removed = removed or set()
        roots = [self.Node(eid, 0, [], sscore) for eid, sscore in seeds[:3]]
        results: list[tuple[float, list[dict]]] = []
        for _ in range(self.simulations):
            root = self.rng.choice(roots)
            node = root
            while self._expandable(node, removed, expected_hops) and node.children:
                log_n = math.log(node.visits + 1)
                node = max(node.children, key=lambda c: c.value / max(1, c.visits) +
                           1.4 * math.sqrt(log_n / max(1, c.visits)))
            if self._expandable(node, removed, expected_hops):
                node = self._expand(node, question, removed, expected_hops, rel_hint) or node
            val = self._rollout(node, question, removed, expected_hops, rel_hint)
            # 回溯
            cur = node
            while cur is not None:
                cur.visits += 1
                cur.value += val
                cur = cur.parent
            if node.depth == expected_hops:
                results.append((val, _as_path_dicts(node.steps)))
        results.sort(key=lambda x: -x[0])
        return [p for _, p in results[:10]]


class GeneticPathOptimizer:
    """遗传算法：以语义对齐度 + 证据置信度 + 路径完整性为适应度优化候选路径。"""

    def __init__(self, kg: KnowledgeGraph, guide: SemanticGuide,
                 generations: int = GA_GENERATIONS, pop_size: int = GA_POP_SIZE, seed: int = 11):
        self.kg, self.guide, self.generations, self.pop_size = kg, guide, generations, pop_size
        self.rng = random.Random(seed)

    def fitness(self, question: str, steps: list[PathCandidate], expected_hops: int,
                seed_score: float, removed: set[str], rel_hint: list[str] | None = None) -> float:
        f = self.guide.path_score(question, _as_path_dicts(steps), seed_score, rel_hint)
        if len(steps) != expected_hops:
            f -= 0.35 * abs(expected_hops - len(steps))
        return f

    def _mutate(self, steps: list[PathCandidate], question: str,
                expected_hops: int, removed: set[str],
                rel_hint: list[str] | None = None) -> list[PathCandidate]:
        if not steps:
            return steps
        s = list(steps)
        idx = self.rng.randrange(len(s))
        cur = _start(s[idx])
        visited = {_start(x) for x in s[:idx]} | {cur}
        cands = [(self.guide.step_score(question, rel, nxt, conf, idx, rel_hint),
                  _make_candidate(cur, rel, d, nxt, conf, eid))
                 for rel, d, nxt, conf, eid in self.kg.neighbors(cur, removed)
                 if nxt not in visited]
        if not cands:
            return s[:-1] if len(s) > 1 else s
        cands.sort(key=lambda x: -x[0])
        pick = (cands[0][1] if self.rng.random() < 0.6
                else self.rng.choice(cands[:min(4, len(cands))])[1])
        # 从变异点重铺后续边，严格保证每一步都是图谱中真实存在的边
        out = s[:idx] + [pick]
        visited = {_start(x) for x in s[:idx]} | {_start(out[0]), _end(pick)}
        for j in range(idx + 1, len(s)):
            cur = _end(out[-1])
            nxt_cands = [(self.guide.step_score(question, rel, nxt, conf, j, rel_hint),
                          _make_candidate(cur, rel, d, nxt, conf, eid))
                         for rel, d, nxt, conf, eid in self.kg.neighbors(cur, removed)
                         if nxt not in visited]
            if not nxt_cands:
                break
            nxt_cands.sort(key=lambda x: -x[0])
            step = nxt_cands[0][1]
            out.append(step)
            visited.add(_end(step))
        return out

    def optimize(self, question: str, candidates: list[list[dict]],
                 seeds: list[tuple[str, float]], expected_hops: int,
                 removed: set[str] | None = None,
                 rel_hint: list[str] | None = None) -> list[list[dict]]:
        removed = removed or set()
        seed_map = dict(seeds)
        pop: list[list[PathCandidate]] = []
        for p in candidates:
            steps = [PathCandidate(**s) for s in p]
            if steps and _start(steps[0]) in seed_map:
                pop.append(steps)
        # 用随机游走补足种群多样性
        for _ in range(max(0, self.pop_size - len(pop))):
            eid, sscore = self.rng.choice(seeds[:5])
            steps = []
            cur = eid
            visited = {cur}
            for hop in range(expected_hops):
                cands = [(self.guide.step_score(question, rel, nxt, conf, hop, rel_hint),
                          _make_candidate(cur, rel, d, nxt, conf, eid2))
                         for rel, d, nxt, conf, eid2 in self.kg.neighbors(cur, removed)
                         if nxt not in visited]
                if not cands:
                    break
                cands.sort(key=lambda x: -x[0])
                pick = (cands[0][1] if self.rng.random() < 0.5
                        else self.rng.choice(cands[:min(4, len(cands))])[1])
                steps.append(pick)
                visited.add(_end(pick))
                cur = _end(pick)
            if steps:
                pop.append(steps)
        if not pop:
            return []
        for _ in range(self.generations):
            scored = [(self.fitness(question, ind, expected_hops,
                                    seed_map.get(_start(ind[0]), 0.5), removed, rel_hint), ind) for ind in pop]
            scored.sort(key=lambda x: -x[0])
            elite = [ind for _, ind in scored[:max(2, self.pop_size // 4)]]
            next_pop = list(elite)
            while len(next_pop) < self.pop_size:
                def select():
                    a, b = self.rng.choice(scored), self.rng.choice(scored)
                    return a[1] if a[0] >= b[0] else b[1]
                p1, p2 = select(), select()
                # 前缀交叉：若共享中间实体则拼接后缀
                shared = [i for i, s in enumerate(p1)
                          if i + 1 < len(p2) and _end(s) == _start(p2[1])]
                if shared:
                    k = shared[0]
                    child = p1[:k + 1] + p2[1:]
                else:
                    child = list(p1) if self.rng.random() < 0.5 else list(p2)
                if self.rng.random() < 0.55:
                    child = self._mutate(child, question, expected_hops, removed, rel_hint)
                next_pop.append(child)
            pop = next_pop
        final = [(self.fitness(question, ind, expected_hops, seed_map.get(_start(ind[0]), 0.5), removed, rel_hint), ind)
                 for ind in pop]
        final.sort(key=lambda x: -x[0])
        out = []
        seen = set()
        for _, ind in final:
            key = tuple((s.subj, s.rel, s.obj) for s in ind)
            if key not in seen:
                seen.add(key)
                out.append(_as_path_dicts(ind))
        return out[:10]
