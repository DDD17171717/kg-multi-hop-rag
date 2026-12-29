"""两阶段检索：BM25 稀疏检索 + 小样本对比式检索增强（Hard Negatives + InfoNCE）。

特征采用定长稠密向量（list[float]），减少高频小字典分配，兼容不同 Python 构建。
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

from config import BM25_WEIGHT, CONTRASTIVE_DIM, CONTRASTIVE_EPOCHS, CONTRASTIVE_LR
from .graph import KnowledgeGraph, char_ngrams, stable_hash, word_tokens


class BM25Retriever:
    def __init__(self, kg: KnowledgeGraph, k1: float = 1.5, b: float = 0.75):
        self.kg = kg
        self.k1, self.b = k1, b
        self.docs: dict[str, dict[str, int]] = {}
        self.df: dict[str, int] = defaultdict(int)
        self._idf: dict[str, float] = {}
        self.surfaces: dict[str, list[str]] = {}
        self._build()

    def _entity_terms(self, eid: str) -> dict[str, int]:
        e = self.kg.entities[eid]
        surfaces = [e["zh"], e["en"]]
        if e.get("has_lres_alias"):
            surfaces.append(e["lres"])
        tf: dict[str, int] = defaultdict(int)
        for s in surfaces:
            for t in char_ngrams(s):
                tf[t] += 1
            for t in word_tokens(s):
                tf[t] += 1
        self.surfaces[eid] = [s.lower() for s in surfaces if len(s) >= 2]
        return dict(tf)

    def _build(self):
        for eid in self.kg.entities:
            tf = self._entity_terms(eid)
            self.docs[eid] = tf
            for t in tf:
                self.df[t] += 1
        self.avg_len = sum(sum(d.values()) for d in self.docs.values()) / max(1, len(self.docs))
        self.N = len(self.docs)

    def query_terms(self, question: str) -> dict[str, int]:
        tf: dict[str, int] = defaultdict(int)
        for t in char_ngrams(question):
            tf[t] += 1
        for t in word_tokens(question):
            tf[t] += 1
        return dict(tf)

    def idf(self, term: str) -> float:
        v = self._idf.get(term)
        if v is None:
            df = self.df.get(term, 0)
            v = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
            self._idf[term] = v
        return v

    def score(self, question: str, eid: str, qtf: dict[str, int] | None = None) -> float:
        qtf = qtf or self.query_terms(question)
        dtf = self.docs.get(eid)
        if not dtf:
            return 0.0
        dlen = sum(dtf.values())
        s = 0.0
        for t, qf in qtf.items():
            f = dtf.get(t, 0)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dlen / max(1e-9, self.avg_len))
            s += self.idf(t) * qf * (f * (self.k1 + 1)) / denom
        return s

    def surface_bonus(self, question: str, eid: str) -> float:
        """精确表面命中加成：问句直接提及实体中文名/英文名/已登记低资源别名。"""
        low = question.lower()
        best = 0.0
        for s in self.surfaces.get(eid, []):
            if s in low:
                best = max(best, len(s) / max(1, len(low)))
        return best

    def top_k(self, question: str, k: int = 20, removed: set[str] | None = None) -> list[tuple[str, float]]:
        qtf = self.query_terms(question)
        scores = []
        for eid in self.docs:
            s = self.score(question, eid, qtf)
            bonus = self.surface_bonus(question, eid)
            if bonus:
                s += 6.0 * bonus
            if s > 0:
                scores.append((eid, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]


class ContrastiveRetriever:
    """小样本特征校准 + 对比式检索：学习 (问题, 实体) 兼容性打分函数。

    特征：跨语言字符 n-gram 匹配、实体类型 × 问句词、关系关键词 × 实体参与关系、
    语言标记 × 实体类型。训练目标：以 BM25 难负样本构造 InfoNCE 损失。
    """

    def __init__(self, kg: KnowledgeGraph, dim: int = CONTRASTIVE_DIM):
        self.kg = kg
        self.dim = dim
        self.w = [0.0] * dim
        self.trained = False
        self._ent_ng: dict[str, set[str]] = {}
        self._ent_words: dict[str, set[str]] = {}
        self._ent_rels: dict[str, set[str]] = {}
        self._q_cache: dict[tuple[str, str], tuple] = {}
        self._vec_cache: dict[tuple[str, str, str], list[float]] = {}
        for eid, e in kg.entities.items():
            surfaces = [e["zh"], e["en"]] + ([e["lres"]] if e.get("has_lres_alias") else [])
            ng, wd = set(), set()
            for s in surfaces:
                ng |= char_ngrams(s)
                wd |= word_tokens(s)
            self._ent_ng[eid] = ng
            self._ent_words[eid] = wd
            rels = {r for r, _, _, _ in kg.out_by_entity.get(eid, [])}
            rels |= {r for r, _, _, _ in kg.in_by_entity.get(eid, [])}
            self._ent_rels[eid] = rels

    def _query_side(self, question: str, lang: str):
        key = (question, lang)
        if key not in self._q_cache:
            low = question.lower()
            qn = char_ngrams(question)
            qw = word_tokens(question)
            hit_rels = [rel for rel, kws in self.kg.relation_keywords().items()
                        if any(k in low for k in kws)]
            self._q_cache[key] = (qn, qw, hit_rels)
        return self._q_cache[key]

    def features(self, question: str, eid: str, lang: str = "zh") -> list[float]:
        key = (question, lang, eid)
        v = self._vec_cache.get(key)
        if v is not None:
            return v
        if len(self._vec_cache) > 40000:
            self._vec_cache.clear()
        e = self.kg.entities[eid]
        f = [0.0] * self.dim
        qn, qw, hit_rels = self._query_side(question, lang)
        for g in qn & self._ent_ng[eid]:
            f[stable_hash("ng:" + g, self.dim)] += 1.0 / math.sqrt(len(g))
        for t in qw & self._ent_words[eid]:
            f[stable_hash("w:" + t, self.dim)] += 1.4
        for t in qw:
            f[stable_hash("qt:" + t + "|" + e["type"], self.dim)] += 0.35
        related_rels = self._ent_rels[eid]
        for rel in hit_rels:
            f[stable_hash("rel:" + rel, self.dim)] += 0.6
            if rel in related_rels:
                f[stable_hash("relent:" + rel + "|" + e["type"], self.dim)] += 0.5
        f[stable_hash("lang:" + lang + "|" + e["type"], self.dim)] += 0.3
        norm = math.sqrt(sum(x * x for x in f)) or 1.0
        v = [x / norm for x in f]
        self._vec_cache[key] = v
        return v

    def score(self, question: str, eid: str, lang: str = "zh") -> float:
        f = self.features(question, eid, lang)
        w = self.w
        return sum(f[i] * w[i] for i in range(self.dim))

    def fit(self, few_shot: list[dict], bm25: BM25Retriever,
            epochs: int = CONTRASTIVE_EPOCHS, lr: float = CONTRASTIVE_LR,
            seed: int = 42) -> dict:
        """用少量有标注样本 + BM25 难负样本训练线性对比打分器。"""
        rng = random.Random(seed)
        self.w = [rng.uniform(-0.02, 0.02) for _ in range(self.dim)]
        records = []
        for s in few_shot:
            if not s["answerable"]:
                continue
            q, pos = s["question"], s["seed_entity"]
            negs = [eid for eid, _ in bm25.top_k(q, k=18) if eid != pos][:8]
            if not negs:
                continue
            records.append((self.features(q, pos, s["lang"]),
                            [self.features(q, n, s["lang"]) for n in negs]))
        if not records:
            self.trained = True
            return {"epochs": 0, "pairs": 0, "loss_start": 0.0, "loss_end": 0.0}

        def loss_and_grad():
            ce = 0.0
            grad = [0.0] * self.dim
            w = self.w
            for pf, nfs in records:
                sp = sum(pf[i] * w[i] for i in range(self.dim))
                sn = [sum(nf[i] * w[i] for i in range(self.dim)) for nf in nfs]
                m = max([sp] + sn)
                ep, en_ = math.exp(sp - m), [math.exp(x - m) for x in sn]
                z = ep + sum(en_)
                ce -= math.log(ep / z)
                pp = ep / z
                for i in range(self.dim):
                    grad[i] += (pp - 1.0) * pf[i]
                for nf, e_ in zip(nfs, en_):
                    pn = e_ / z
                    for i in range(self.dim):
                        grad[i] += pn * nf[i]
            n = len(records)
            return ce / n, [g / n + 0.001 * w[i] for i, g in enumerate(grad)]

        start, _ = loss_and_grad()
        for _ in range(epochs):
            _, g = loss_and_grad()
            for i in range(self.dim):
                self.w[i] -= lr * g[i]
        end, _ = loss_and_grad()
        self.trained = True
        return {"epochs": epochs, "pairs": len(records),
                "loss_start": round(start, 4), "loss_end": round(end, 4)}


class HybridRetriever:
    def __init__(self, kg: KnowledgeGraph, alpha: float = BM25_WEIGHT):
        self.kg = kg
        self.alpha = alpha
        self.bm25 = BM25Retriever(kg)
        self.contrastive = ContrastiveRetriever(kg)

    def fit(self, few_shot: list[dict], dev: list[dict]) -> dict:
        info = self.contrastive.fit(few_shot, self.bm25)
        dsamples = [s for s in dev if s["answerable"]]
        pre = []
        for s in dsamples:
            q, lang = s["question"], s["lang"]
            bm = self.bm25.top_k(q, k=25)
            mx = bm[0][1] if bm else 1.0
            bmap = {e: v / max(mx, 1e-9) for e, v in bm}
            cmap = {e: self.contrastive.score(q, e, lang) for e in self.kg.entities}
            pre.append((bmap, cmap, s["seed_entity"]))
        best = (-1.0, self.alpha)
        for a in [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]:
            hits = 0
            for bmap, cmap, gold in pre:
                scored = {}
                for e, b in bmap.items():
                    scored[e] = a * b + (1 - a) * cmap[e] + 0.6 * self.bm25.surface_bonus(q, e)
                if a < 1.0:
                    for e, c in cmap.items():
                        if e not in scored:
                            scored[e] = (1 - a) * c + 0.6 * self.bm25.surface_bonus(q, e)
                top = sorted(scored, key=lambda e: -scored[e])[:5]
                hits += int(gold in top)
            acc = hits / max(1, len(dsamples))
            if acc > best[0]:
                best = (acc, a)
        self.alpha = best[1]
        info["dev_seed_hit@5"] = round(best[0], 4)
        info["alpha"] = self.alpha
        return info

    def retrieve(self, question: str, lang: str = "zh", k: int = 5,
                 alpha: float | None = None, removed: set[str] | None = None) -> list[str]:
        a = self.alpha if alpha is None else alpha
        bm = self.bm25.top_k(question, k=25, removed=removed)
        mx = bm[0][1] if bm else 1.0
        scored: dict[str, float] = {}
        for eid, s in bm:
            scored[eid] = (a * (s / max(mx, 1e-9)) + (1 - a) * self.contrastive.score(question, eid, lang)
                           + 0.6 * self.bm25.surface_bonus(question, eid))
        if a < 1.0:
            for eid in self.kg.entities:
                if eid in scored:
                    continue
                c = self.contrastive.score(question, eid, lang)
                if c > 0.05:
                    scored[eid] = (1 - a) * c
        return [eid for eid, _ in sorted(scored.items(), key=lambda x: -x[1])[:k]]


def evaluate_seed_retrieval(retriever: HybridRetriever, samples: list[dict],
                            alpha: float | None = None) -> dict:
    h1 = h5 = n = 0
    for s in samples:
        if not s["answerable"]:
            continue
        n += 1
        top = retriever.retrieve(s["question"], s["lang"], k=5, alpha=alpha,
                                 removed=set(s.get("removed_edges", [])))
        h5 += int(s["seed_entity"] in top)
        h1 += int(bool(top) and top[0] == s["seed_entity"])
    return {"n": n, "seed_hits@1": round(h1 / max(1, n), 4), "seed_hits@5": round(h5 / max(1, n), 4)}
