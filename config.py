"""全局配置：低资源多跳知识图谱推理系统。

所有路径均相对项目根目录解析，便于直接上传 GitHub 后运行。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
BENCHMARK_PATH = DATA_DIR / "benchmark.json"
FRONTEND_DIR = ROOT / "frontend"

# 检索与推理超参数（可通过环境变量覆盖）
TOP_K_SEED = int(os.getenv("KMR_TOP_K_SEED", "5"))
BM25_WEIGHT = float(os.getenv("KMR_BM25_WEIGHT", "0.55"))
CONTRASTIVE_EPOCHS = int(os.getenv("KMR_CONTRASTIVE_EPOCHS", "120"))
CONTRASTIVE_LR = float(os.getenv("KMR_CONTRASTIVE_LR", "0.05"))
CONTRASTIVE_DIM = 96
MCTS_SIMULATIONS = int(os.getenv("KMR_MCTS_SIMULATIONS", "60"))
GA_GENERATIONS = int(os.getenv("KMR_GA_GENERATIONS", "18"))
GA_POP_SIZE = int(os.getenv("KMR_GA_POP_SIZE", "16"))
MAX_HOPS = 3

# 可选：OpenAI 兼容大模型语义引导（无 key 时自动回退到本地语义引导器）
LLM_API_BASE = os.getenv("KMR_LLM_API_BASE", "")
LLM_API_KEY = os.getenv("KMR_LLM_API_KEY", "")
LLM_MODEL = os.getenv("KMR_LLM_MODEL", "")

# Web 服务
HOST = os.getenv("KMR_HOST", "127.0.0.1")
PORT = int(os.getenv("KMR_PORT", "8765"))
