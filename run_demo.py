"""命令行演示：展示检索、推理、证据核验与主动拒答全过程。

运行：python run_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import RESULTS_DIR
from src.graph import KnowledgeGraph
from src.pipeline import ReasoningSystem, SystemConfig
from src.reasoning import _end_dict, _start_dict


def main():
    kg = KnowledgeGraph()
    sys_ = ReasoningSystem(kg, SystemConfig())
    fs, dev, test = kg.splits("few_shot"), kg.splits("dev"), kg.splits("test")
    fit = sys_.fit(fs, dev)
    print("=" * 70)
    print(f"基准：{kg.stats()['entities']} 实体 / {kg.stats()['edges']} 边 / {kg.stats()['questions']} 问")
    print(f"检索融合系数 alpha={fit['retrieval'].get('alpha')}，"
          f"校准 T={fit['calibration'].get('temperature')}，θ={fit['calibration'].get('threshold')}")
    print("=" * 70)

    picks = []
    for lang in ("zh", "en", "lres"):
        picks.append(next(s for s in test if s["answerable"] and s["lang"] == lang))
    picks.append(next(s for s in test if not s["answerable"]))

    for s in picks:
        print(f"\n[{s['id']} | {s['lang']} | {s['hops']}跳 | 可回答={s['answerable']}]")
        print("问题：", s["question"])
        r = sys_.answer(s["question"], s["lang"], set(s.get("removed_edges", [])))
        for t in r.trace:
            print("  ·", t)
        print("答案：", r.answer_text if not r.abstain else "【主动拒答】")
        print(f"校准置信度：{r.confidence:.3f} | {r.reason}")
        if r.paths:
            p = r.paths[0]
            chain = kg.name(_start_dict(p[0]), "zh")
            for step in p:
                chain += f" --{step['rel']}({step['conf']:.2f})--> " + kg.name(_end_dict(step), "zh")
            print("证据链：", chain)
        print("-" * 70)

    mp = RESULTS_DIR / "evaluation.md"
    if mp.exists():
        print("\n最新完整评测结果见 results/evaluation.md")


if __name__ == "__main__":
    main()
