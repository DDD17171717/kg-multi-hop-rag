"""知识图谱数据结构与多语言文本特征工具（仅依赖标准库）。"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

from config import BENCHMARK_PATH

PUNCT_CHARS = "《》（）()[]，。！？?：:；;、·\"'-_—…，,.!;: \t\n\r"
_TRANS = str.maketrans({c: " " for c in PUNCT_CHARS})


def normalize(text: str) -> str:
    return " ".join(text.lower().translate(_TRANS).split())


def char_ngrams(text: str, ns=(2, 3)) -> set[str]:
    s = normalize(text).replace(" ", "")
    out: set[str] = set()
    for n in ns:
        for i in range(len(s) - n + 1):
            out.add(s[i:i + n])
    return out


def word_tokens(text: str) -> set[str]:
    """纯字符串扫描，避免高频正则调用。"""
    out: set[str] = set()
    buf: list[str] = []
    for ch in text.lower():
        if ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            buf.append(ch)
        else:
            if buf:
                out.add("".join(buf))
                buf.clear()
            if "\u4e00" <= ch <= "\u9fff":
                out.add(ch)
    if buf:
        out.add("".join(buf))
    return out


def stable_hash(s: str, dim: int) -> int:
    h = 2166136261
    for ch in s.encode("utf-8"):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
    return h % dim


class KnowledgeGraph:
    def __init__(self, path: Path | str = BENCHMARK_PATH):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.meta = data["meta"]
        self.relations = data["relations"]
        self.entities = data["entities"]
        self.edges = data["edges"]
        self.samples = data["samples"]
        self.out: dict[tuple[str, str], tuple[str, float, str]] = {}
        self.in_: dict[tuple[str, str], tuple[str, float, str]] = {}
        self.out_by_entity: dict[str, list[tuple[str, str, float, str]]] = defaultdict(list)
        self.in_by_entity: dict[str, list[tuple[str, str, float, str]]] = defaultdict(list)
        for eid, e in self.edges.items():
            self.out[(e["subj"], e["rel"])] = (e["obj"], e["conf"], eid)
            self.in_[(e["obj"], e["rel"])] = (e["subj"], e["conf"], eid)
            self.out_by_entity[e["subj"]].append((e["rel"], e["obj"], e["conf"], eid))
            self.in_by_entity[e["obj"]].append((e["rel"], e["subj"], e["conf"], eid))

    def neighbors(self, entity: str, removed: set[str] | None = None):
        """返回 (rel, direction, neighbor, conf, edge_id)，direction=+1 出边/-1 入边。"""
        removed = removed or set()
        for rel, obj, conf, eid in self.out_by_entity.get(entity, []):
            if eid not in removed:
                yield rel, 1, obj, conf, eid
        for rel, subj, conf, eid in self.in_by_entity.get(entity, []):
            if eid not in removed:
                yield rel, -1, subj, conf, eid

    def name(self, eid: str, lang: str = "zh") -> str:
        e = self.entities.get(eid, {})
        if lang == "en" and e.get("en"):
            return e["en"]
        if lang == "lres" and e.get("has_lres_alias"):
            return e["lres"]
        return e.get("zh", eid)

    def relation_keywords(self) -> dict[str, list[str]]:
        return {rel: info["keywords"] for rel, info in self.relations.items()}

    def splits(self, name: str) -> list[dict]:
        return [s for s in self.samples if s["split"] == name]

    def stats(self) -> dict:
        types = defaultdict(int)
        for e in self.entities.values():
            types[e["type"]] += 1
        langs = defaultdict(int)
        for s in self.samples:
            langs[s["lang"]] += 1
        return {
            "entities": len(self.entities),
            "edges": len(self.edges),
            "relations": len(self.relations),
            "entity_types": dict(types),
            "questions": len(self.samples),
            "by_language": dict(langs),
            "answerable": sum(1 for s in self.samples if s["answerable"]),
            "unanswerable": sum(1 for s in self.samples if not s["answerable"]),
        }


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)
