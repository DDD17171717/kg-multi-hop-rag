"""可复现对比实验与消融分析。

运行：python src/evaluation.py
产出：results/evaluation.json、results/evaluation.md
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.graph import KnowledgeGraph
from src.pipeline import ReasoningSystem, SystemConfig
from src.retrieval import evaluate_seed_retrieval
from config import RESULTS_DIR

CONFIGS = [
    SystemConfig(use_contrastive=False, use_mcts=False, use_ga=False,
                 use_calibration=False, use_verifier=False, name="BM25+A*"),
    SystemConfig(use_contrastive=False, use_mcts=False, use_ga=True,
                 use_calibration=False, use_verifier=False, name="BM25+A*+GA"),
    SystemConfig(use_contrastive=False, use_mcts=True, use_ga=True,
                 use_calibration=False, use_verifier=False, name="BM25+MCTS+GA"),
    SystemConfig(use_contrastive=True, use_mcts=True, use_ga=True,
                 use_calibration=False, use_verifier=False, name="Full-无校准核验"),
    SystemConfig(use_contrastive=False, use_mcts=True, use_ga=True,
                 use_calibration=True, use_verifier=True, name="Full-无对比检索"),
    SystemConfig(use_contrastive=True, use_mcts=True, use_ga=True,
                 use_calibration=True, use_verifier=True, name="Full-Hybrid"),
]


def ece(probs: list[float], labels: list[int], bins: int = 10) -> float:
    out = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == bins - 1 and p >= hi)]
        if idx:
            out += len(idx) / len(probs) * abs(
                sum(probs[i] for i in idx) / len(idx) - sum(labels[i] for i in idx) / len(idx))
    return out


def path_f1(pred: list[dict], gold: list[dict]) -> float:
    p = {s["edge_id"] for s in pred}
    g = {s["edge_id"] for s in gold}
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    r = len(p & g) / len(p)
    rec = len(p & g) / len(g)
    return 2 * r * rec / (r + rec) if r + rec else 0.0


def evaluate_one(kg: KnowledgeGraph, cfg: SystemConfig, few_shot, dev, test) -> dict:
    sys = ReasoningSystem(kg, cfg)
    t0 = time.time()
    fit_info = sys.fit(few_shot, dev)
    fit_sec = time.time() - t0

    ans_samples = [s for s in test if s["answerable"]]
    unans_samples = [s for s in test if not s["answerable"]]
    hits1 = hits3 = mrr = 0
    pf1 = 0.0
    answered = correct = 0
    abstain = 0
    labels, confs = [], []
    by_lang = defaultdict(lambda: {"n": 0, "hits1": 0, "pf1": 0.0})
    by_hops = defaultdict(lambda: {"n": 0, "hits1": 0, "pf1": 0.0})
    latencies = []
    details = []

    t1 = time.time()
    for s in ans_samples:
        st = time.time()
        r = sys.answer(s["question"], s["lang"], set(s.get("removed_edges", [])))
        latencies.append((time.time() - st) * 1000)
        gold = s["answer"]
        cands = r.candidates[:3]
        h1 = int(bool(cands) and cands[0] == gold)
        h3 = int(gold in cands)
        rank = cands.index(gold) + 1 if gold in cands else None
        hits1 += h1
        hits3 += h3
        mrr += 1 / rank if rank else 0.0
        f1 = path_f1(r.paths[0] if r.paths else [], s["gold_path"])
        pf1 += f1
        if not r.abstain:
            answered += 1
            correct += int(r.answer == gold)
        else:
            abstain += 1
        labels.append(int(not r.abstain and r.answer == gold))
        confs.append(r.confidence)
        by_lang[s["lang"]]["n"] += 1
        by_lang[s["lang"]]["hits1"] += h1
        by_lang[s["lang"]]["pf1"] += f1
        by_hops[s["hops"]]["n"] += 1
        by_hops[s["hops"]]["hits1"] += h1
        by_hops[s["hops"]]["pf1"] += f1
        details.append({"id": s["id"], "lang": s["lang"], "hops": s["hops"],
                        "gold": s["answer_text"], "pred": r.answer_text,
                        "abstain": r.abstain, "conf": round(r.confidence, 3), "path_f1": round(f1, 3)})

    unans_correct_abstain = 0
    for s in unans_samples:
        r = sys.answer(s["question"], s["lang"], set(s.get("removed_edges", [])))
        if r.abstain:
            unans_correct_abstain += 1
        labels.append(int(r.abstain))
        confs.append(r.confidence)
        details.append({"id": s["id"], "lang": s["lang"], "hops": s["hops"],
                        "gold": None, "pred": r.answer_text, "abstain": r.abstain,
                        "conf": round(r.confidence, 3), "path_f1": 1.0 if r.abstain else 0.0})

    n = len(ans_samples)
    nu = len(unans_samples)
    metrics = {
        "name": cfg.name,
        "flags": cfg.__dict__,
        "fit": fit_info,
        "fit_sec": round(fit_sec, 2),
        "eval_sec": round(time.time() - t1, 2),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "answerable_n": n,
        "hits@1": round(hits1 / n, 4),
        "hits@3": round(hits3 / n, 4),
        "mrr": round(mrr / n, 4),
        "path_f1": round(pf1 / n, 4),
        "accuracy": round(correct / n, 4),
        "abstention_rate": round(abstain / n, 4),
        "hallucination_rate": round((answered - correct) / max(1, answered), 4),
        "unanswerable_n": nu,
        "correct_abstention_rate": round(unans_correct_abstain / max(1, nu), 4),
        "false_answer_rate": round((nu - unans_correct_abstain) / max(1, nu), 4),
        "ece": round(ece(confs, labels), 4),
        "by_language": {k: {"n": v["n"], "hits@1": round(v["hits1"] / v["n"], 4),
                            "path_f1": round(v["pf1"] / v["n"], 4)}
                        for k, v in sorted(by_lang.items())},
        "by_hops": {str(k): {"n": v["n"], "hits@1": round(v["hits1"] / v["n"], 4),
                             "path_f1": round(v["pf1"] / v["n"], 4)}
                    for k, v in sorted(by_hops.items())},
    }
    return {"metrics": metrics, "details": details}


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    # 单配置模式：每个配置独立进程执行，避免长时间运行导致的解释器不稳定
    if args and args[0] == "--config":
        idx = int(args[1])
        cfg = CONFIGS[idx]
        kg = KnowledgeGraph()
        out = evaluate_one(kg, cfg, kg.splits("few_shot"), kg.splits("dev"), kg.splits("test"))
        (RESULTS_DIR / f"part_{idx}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        m = out["metrics"]
        print(f"[{idx}] {cfg.name}: Hits@1={m['hits@1']:.3f} PathF1={m['path_f1']:.3f} "
              f"Halluc={m['hallucination_rate']:.3f} Abstain@unans={m['correct_abstention_rate']:.3f} "
              f"ECE={m['ece']:.3f} Lat={m['avg_latency_ms']}ms", flush=True)
        return

    kg = KnowledgeGraph()
    few_shot, dev, test = kg.splits("few_shot"), kg.splits("dev"), kg.splits("test")
    configs = []
    for i in range(len(CONFIGS)):
        p = RESULTS_DIR / f"part_{i}.json"
        if p.exists():
            configs.append(json.loads(p.read_text(encoding="utf-8")))
    if len(configs) < len(CONFIGS):
        print("缺少部分配置结果，请逐个运行：python src/evaluation.py --config <0..%d>" % (len(CONFIGS) - 1))
        return
    full_part = configs[-1]["metrics"]
    results = {
        "benchmark": kg.stats(),
        "seed_retrieval_full": {"n": full_part["answerable_n"],
                                "note": "各配置种子检索由 dev 拟合，详见 part_*.json"},
        "fit_full": full_part["fit"],
        "configs": configs,
    }
    (RESULTS_DIR / "evaluation.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS_DIR / "evaluation_details.json").write_text(
        json.dumps({c["metrics"]["name"]: c["details"] for c in results["configs"]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(results)
    print("saved results/evaluation.json and results/evaluation.md")


def write_markdown(results: dict):
    lines = [
        "# 实验评测结果（自动生成，可复现）",
        "",
        f"基准规模：{results['benchmark']['entities']} 实体、{results['benchmark']['edges']} 边、"
        f"{results['benchmark']['questions']} 问（{results['benchmark']['answerable']} 可回答 + "
        f"{results['benchmark']['unanswerable']} 不可回答）。",
        "",
        "完整系统训练/校准信息见 evaluation.json 的 fit_full 字段。",
        "",
        "| 配置 | Hits@1 | Hits@3 | MRR | 路径F1 | 幻觉率 | 可回答拒答率 | 不可回答正确拒答率 | ECE | 平均延迟(ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in results["configs"]:
        m = c["metrics"]
        lines.append(f"| {m['name']} | {m['hits@1']:.3f} | {m['hits@3']:.3f} | {m['mrr']:.3f} | "
                     f"{m['path_f1']:.3f} | {m['hallucination_rate']:.3f} | {m['abstention_rate']:.3f} | "
                     f"{m['correct_abstention_rate']:.3f} | {m['ece']:.3f} | {m['avg_latency_ms']:.1f} |")
    full_m = next(c["metrics"] for c in results["configs"] if c["metrics"]["name"] == "Full-Hybrid")
    lines += ["", "## Full-Hybrid 分语言 / 分跳数表现", "",
              "| 语言 | 样本数 | Hits@1 | 路径F1 |", "|---|---:|---:|---:|"]
    for k, v in full_m["by_language"].items():
        lines.append(f"| {k} | {v['n']} | {v['hits@1']:.3f} | {v['path_f1']:.3f} |")
    lines += ["", "| 跳数 | 样本数 | Hits@1 | 路径F1 |", "|---|---:|---:|---:|"]
    for k, v in full_m["by_hops"].items():
        lines.append(f"| {k} | {v['n']} | {v['hits@1']:.3f} | {v['path_f1']:.3f} |")
    (RESULTS_DIR / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
