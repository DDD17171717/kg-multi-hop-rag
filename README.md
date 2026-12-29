# 面向低资源语言的知识图谱检索增强多跳推理系统

《人工智能》选修课期末课程项目（2026 秋）配套代码仓库。围绕「问题—方法—验证」主线，实现一个融合 **BM25 + 小样本对比式检索、A\* / MCTS 路径搜索、遗传算法路径优化、大模型语义引导（可离线）、少样本特征校准与证据链核验** 的多跳问答系统，并提供 Web 演示界面与可复现对比实验。

> **零重型依赖**：仅使用 Python 标准库即可运行（Python ≥ 3.9），可选接入 OpenAI 兼容大模型 API。

## 1. 快速开始

```bash
# 1) 生成（或重建）自建基准数据，已随仓库提供 data/benchmark.json
python data/build_dataset.py

# 2) 运行对比实验（生成 results/evaluation.json / evaluation.md）
python src/evaluation.py --config 5   # 完整系统；--config 0..5 为各对比/消融配置
python src/evaluation.py              # 汇总已生成结果

# 3) 启动 Web 演示
python app.py
# 浏览器打开 http://127.0.0.1:8765

# 4) 命令行演示
python run_demo.py

# 5) 单元测试
python -m unittest discover -s tests -v
```

可选接入大模型语义引导（不配置时自动使用本地语义引导器，完全离线可用）：

```bash
export KMR_LLM_API_BASE="https://api.example.com/v1"
export KMR_LLM_API_KEY="your-key"
export KMR_LLM_MODEL="your-model"
```

> **Windows + Python 3.13 提示**：个别 3.13 构建在长时间纯 Python 循环中会出现解释器偶发崩溃；如遇到，建议在命令行设置 `PYTHONMALLOC=malloc` 后运行，或逐个执行 `python src/evaluation.py --config <0..5>`。

## 2. 目录结构

```
.
├── app.py                     # Web 后端（标准库 http.server）与 REST API
├── config.py                  # 全局超参数与环境变量配置
├── run_demo.py                # 命令行演示（打印推理轨迹与证据链）
├── data/
│   ├── build_dataset.py       # 确定性生成自建 LR-KG-MH 基准
│   └── benchmark.json         # 576 实体 / 558 边 / 198 问（含 30 条不可回答）
├── src/
│   ├── graph.py               # 知识图谱、邻接索引、多语言文本特征
│   ├── retrieval.py           # BM25 + 精确表面对齐 + 小样本对比式检索（InfoNCE）
│   ├── reasoning.py           # 语义引导（离线/LLM）、A*、MCTS、遗传算法
│   ├── calibration.py         # 问句关系链解析、证据核验、温度缩放与拒答阈值
│   ├── pipeline.py            # 端到端装配与各消融配置开关
│   └── evaluation.py          # 对比实验、指标计算与报告生成
├── frontend/                  # Web 演示界面（原生 HTML/CSS/JS）
├── results/                   # 自动生成的评测结果与人工复核模板
└── tests/                     # 核心模块单元测试
```

## 3. 方法与系统架构

```
自然语言问题（中文 / 英文 / 低资源语言 L-res）
        │
        ├─ 问句解析：最长匹配 + 掩码消歧 → 关系链顺序 + 预期跳数
        │
        ├─ 两阶段检索：BM25（含精确表面命中加成）+ 小样本对比式检索（BM25 难负样本 + InfoNCE）
        │              → Top-K 种子实体
        │
        ├─ 混合推理：A*（启发式路径搜索）＋ MCTS（UCT 探索）→ 候选证据链
        │              → 遗传算法（选择/前缀交叉/重铺变异）优化路径
        │              → 语义引导器（本地关系词/类型对齐，可选 LLM 打分）
        │
        ├─ 证据核验：边一致性、遍历连续性、跳数完整性校验 + 拒答
        │
        └─ 少样本校准：温度缩放 + 阈值学习（dev 24 正例 + 24 断链负例）
                       → 校准置信度 → 作答 / 主动拒答
```

**低资源语言设定**：L-res 由中文拼音经确定性音译变形构造，仅 25% 实体在图谱中登记 L-res 别名，且关系功能词覆盖稀疏，用于模拟低资源场景下词面失配与跨语言检索困难；这是**受控模拟基准**，不冒充任何公开数据集。

**幻觉抑制**：测试集包含 30 条「断链不可回答」样本，系统需在证据不足时输出「无法确定」，而非猜测实体。

## 4. 可复现实验结果

详见 `results/evaluation.md` 与 `results/evaluation.json`。测试集 150 问（120 可回答 + 30 不可回答）：

| 配置 | Hits@1 | 路径 F1 | 幻觉率 | 不可回答正确拒答率 | ECE |
|---|---:|---:|---:|---:|---:|
| BM25+A* | 0.975 | 0.983 | 0.025 | 0.000 | 0.187 |
| BM25+A*+GA | 0.958 | 0.981 | 0.042 | 0.000 | 0.223 |
| BM25+MCTS+GA | 0.950 | 0.972 | 0.050 | 0.000 | 0.223 |
| Full-无校准核验 | 0.958 | 0.981 | 0.042 | 0.000 | 0.216 |
| Full-无对比检索 | 0.950 | 0.975 | 0.009 | 0.533 | 0.170 |
| **Full-Hybrid** | **0.950** | **0.972** | **0.009** | **0.667** | **0.213** |

结论：校准与证据核验将幻觉率从 4.2% 降至 0.9%，并实现对不可回答问题的 66.7% 拒答；对比检索提升低资源语言（L-res）Hits@1 至 0.828，代价是平均延迟约 44 ms（MCTS 模拟开销）。

## 5. 1 分钟运行 DEMO

仓库已附带 `demo/demo_run.avi`（45 秒，不超过 1 分钟）。该视频由 `demo/make_demo_video.py` 基于**真实系统运行结果**逐帧渲染生成，依次展示系统架构、中文 2 跳、英文 3 跳、低资源语言 L-res 3 跳以及断链问题主动拒答，并显示真实推理轨迹、证据链与校准置信度。

重新生成视频：`python demo/make_demo_video.py`（需 Pillow，用于绘制与 JPEG 编码；推理部分仍为零重型依赖）。

如需自行录制 Web 界面屏幕视频，可按以下脚本操作（不超过 1 分钟）：

1. `python app.py`，打开 `http://127.0.0.1:8765`；
2. 0–10 s：展示统计信息与示例问题列表；
3. 10–25 s：点击中文示例，展示答案、校准置信度、推理轨迹与证据链；
4. 25–40 s：点击低资源语言 L-res 示例，展示稀疏别名下的跨语言推理；
5. 40–55 s：点击不可回答示例，展示「主动拒答」与幻觉抑制；
6. 55–60 s：下滑展示对比实验表与 GitHub 仓库地址。

## 6. GitHub 仓库

本项目仓库地址：https://github.com/DDD17171717/kg-multi-hop-rag

如需推送到本地仓库的其他分支或重新上传，可使用以下方式：

```bash
# 方式 A：已安装 GitHub CLI 并登录
gh auth login
gh repo create kg-multi-hop-rag --public --source=. --remote=origin --push

# 方式 B：在 github.com 网页新建空仓库 kg-multi-hop-rag 后
git remote add origin https://github.com/<USERNAME>/kg-multi-hop-rag.git
git push -u origin main
```

上传后请将 `<USERNAME>` 替换为实际 GitHub 用户名，并同步替换课程论文封面与文末「项目源代码」中的仓库地址。

## 7. 已知局限

- 基准为自建合成数据，尽管结构可控、可完全复现，但与真实开放域 KG 的分布复杂度仍有差距；
- 3 跳与低资源语言问题表现弱于 2 跳与中文/英文（详见分语言、分跳数表）；
- 不可回答样本拒答率为 66.7%，仍有约 1/3 断链问题被误作答，需引入更强的证据充分性判别；
- 本地语义引导器依赖关系词表；接入真实大模型后可提升开放域泛化，但需自行配置 API。
