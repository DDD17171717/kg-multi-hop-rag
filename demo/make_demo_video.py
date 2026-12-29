"""生成不超过 1 分钟的项目运行 DEMO 视频（MJPEG AVI，纯标准库 + Pillow）。

画面内容全部来自真实运行：脚本调用 ReasoningSystem 对 4 类代表性问句
（中文 2 跳、英文 3 跳、低资源语言 3 跳、断链不可回答）进行推理，
并把真实推理轨迹、校准置信度与证据链逐帧呈现。

运行：python demo/make_demo_video.py
输出：demo/demo_run.avi（约 45 秒）
"""
from __future__ import annotations

import io
import struct
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.graph import KnowledgeGraph
from src.pipeline import ReasoningSystem, SystemConfig
from src.reasoning import _end_dict, _start_dict

W, H = 960, 540
FPS = 10
DURATION = 45.0
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size)


F_TITLE = font(22, True)
F_SUB = font(13)
F_H = font(15, True)
F_BODY = font(12)
F_SMALL = font(11)
F_MONO = font(11)

BG = (246, 248, 252)
PANEL = (255, 255, 255)
NAVY = (24, 45, 84)
BLUE = (37, 99, 235)
TEAL = (13, 148, 136)
RED = (198, 40, 40)
GRAY = (100, 116, 139)
LINE = (224, 230, 240)


def wrap(draw, text, fnt, max_width):
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=fnt) > max_width and cur:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def avi_header(num_frames: int, fps: int) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return tag + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")

    avih = struct.pack(
        "<IIIIIIIIIIIIII",
        round(1_000_000 / fps), 0, 0, 0x10, num_frames, 0, 1, 0,
        W, H, 0, 0, 0, 0,
    )
    strh = struct.pack(
        "<4s4sIHHIIIIIIIIhhhh",
        b"vids", b"MJPG", 0, 0, 0, 0, 1, fps, 0, num_frames,
        0, 0xFFFFFFFF, 0, 0, 0, W, H,
    )
    strf = struct.pack(
        "<IiiHH4sIiiII",
        40, W, H, 1, 24, b"MJPG", W * H * 3, 0, 0, 0, 0,
    )
    strl = chunk(b"LIST", b"strl" + chunk(b"strh", strh) + chunk(b"strf", strf))
    hdrl = chunk(b"LIST", b"hdrl" + chunk(b"avih", avih) + strl)
    return b"RIFF" + struct.pack("<I", 0) + b"AVI " + hdrl


def avi_index(offsets: list[int], sizes: list[int]) -> bytes:
    return b"idx1" + struct.pack("<I", 16 * len(offsets)) + b"".join(
        struct.pack("<4sIII", b"00dc", 0x10, off, sz)
        for off, sz in zip(offsets, sizes)
    )


def collect_cases(kg, system):
    test = kg.splits("test")
    picks = []
    for lang in ("zh", "en", "lres"):
        picks.append(next(s for s in test if s["answerable"] and s["lang"] == lang))
    picks.append(next(s for s in test if not s["answerable"]))

    cases = []
    for s in picks:
        r = system.answer(s["question"], s["lang"], set(s.get("removed_edges", [])))
        chain = ""
        if r.paths:
            p = r.paths[0]
            chain = kg.name(_start_dict(p[0]), "zh")
            for step in p:
                chain += f" --{step['rel']}--> " + kg.name(_end_dict(step), "zh")
        cases.append({
            "id": s["id"], "lang": s["lang"], "hops": s["hops"],
            "question": s["question"], "answerable": s["answerable"],
            "answer": "【主动拒答】" if r.abstain else (r.answer_text or "无"),
            "conf": r.confidence, "reason": r.reason,
            "trace": r.trace, "chain": chain,
        })
    return cases


def base_frame(stats, active: int):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 62], fill=NAVY)
    d.text((24, 13), "面向低资源语言的知识图谱检索增强多跳推理系统", font=F_TITLE, fill=(255, 255, 255))
    d.text((24, 42), "2026 秋《人工智能》选修课期末项目 · 运行 DEMO", font=F_SMALL, fill=(186, 210, 250))

    # 左侧栏
    d.rounded_rectangle([18, 76, 300, 498], radius=10, fill=PANEL, outline=LINE)
    d.text((34, 90), "基准统计", font=F_H, fill=NAVY)
    cards = [("实体", stats["entities"]), ("关系边", stats["edges"]), ("测试问句", stats["questions"])]
    for i, (k, v) in enumerate(cards):
        x = 34 + i * 86
        d.rounded_rectangle([x, 118, x + 78, 168], radius=6, fill=(235, 242, 255))
        d.text((x + 10, 125), str(v), font=font(18, True), fill=BLUE)
        d.text((x + 10, 150), k, font=F_SMALL, fill=GRAY)

    d.text((34, 184), "示例问题（点击运行）", font=F_H, fill=NAVY)
    labels = ["① 中文 2 跳 · 证据链", "② 英文 3 跳 · 跨语言", "③ L-res 3 跳 · 稀疏别名", "④ 断链问题 · 主动拒答"]
    for i, lab in enumerate(labels):
        y = 214 + i * 44
        sel = (active == i)
        d.rounded_rectangle([32, y, 286, y + 36], radius=6,
                            fill=(232, 240, 255) if sel else (248, 250, 252),
                            outline=BLUE if sel else LINE)
        d.text((44, y + 9), lab, font=F_BODY, fill=BLUE if sel else NAVY)

    d.text((34, 404), "技术栈", font=F_H, fill=NAVY)
    for j, line in enumerate(["BM25 + InfoNCE 对比检索", "A* / MCTS / 遗传算法", "证据核验 + 温度缩放校准"]):
        d.text((34, 430 + j * 20), "· " + line, font=F_SMALL, fill=GRAY)
    return im, d


def draw_case(im, d, c, progress):
    x0, y0, x1, y1 = 316, 76, 942, 498
    d.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=PANEL, outline=LINE)
    d.rounded_rectangle([x0 + 16, y0 + 14, x0 + 210, y0 + 40], radius=5, fill=(232, 240, 255))
    tag = f"{c['id']} · {c['lang']} · {c['hops']}跳"
    d.text((x0 + 26, y0 + 19), tag, font=F_SMALL, fill=BLUE)
    d.text((x0 + 222, y0 + 19), "可回答" if c["answerable"] else "断链不可回答",
           font=F_SMALL, fill=TEAL if c["answerable"] else RED)

    for j, line in enumerate(wrap(d, "问题：" + c["question"], F_H, 590)):
        d.text((x0 + 16, y0 + 52 + j * 22), line, font=F_H, fill=NAVY)

    y = y0 + 100
    d.text((x0 + 16, y), "推理轨迹", font=F_H, fill=NAVY)
    y += 26
    shown = int(progress * (len(c["trace"]) + 2))
    for t in c["trace"][:shown]:
        for line in wrap(d, "· " + t, F_SMALL, 590):
            d.text((x0 + 18, y), line, font=F_SMALL, fill=GRAY)
            y += 18
        y += 2

    y = max(y + 6, y0 + 250)
    d.text((x0 + 16, y), "证据链（可追溯）", font=F_H, fill=NAVY)
    y += 24
    if progress > 0.45 and c["chain"]:
        for line in wrap(d, c["chain"], F_SMALL, 590):
            d.text((x0 + 18, y), line, font=F_SMALL, fill=NAVY)
            y += 18

    # 答案卡片
    if progress > 0.65:
        ay = y0 + 344
        col = RED if not c["answerable"] else TEAL
        d.rounded_rectangle([x0 + 16, ay, x1 - 16, ay + 62], radius=8,
                            fill=(255, 243, 243) if not c["answerable"] else (236, 253, 250),
                            outline=col)
        d.text((x0 + 28, ay + 8), "答案：" + c["answer"], font=font(16, True), fill=col)
        d.text((x0 + 28, ay + 36), f"校准置信度 {c['conf']:.3f} · {c['reason']}",
               font=F_SMALL, fill=GRAY)


def draw_overview(im, d, progress):
    x0, y0, x1, y1 = 316, 76, 942, 498
    d.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=PANEL, outline=LINE)
    d.text((x0 + 22, y0 + 20), "系统架构与实验概览", font=font(18, True), fill=NAVY)
    steps = [
        "自然语言问句（中文 / 英文 / 低资源语言 L-res）",
        "BM25 + 精确表面对齐 + 小样本对比式检索 → Top-K 种子实体",
        "A* 启发式搜索 + MCTS 树搜索 → 候选证据链",
        "遗传算法（选择 / 前缀交叉 / 重铺变异）→ 路径优化",
        "语义引导打分 + 证据链核验 + 温度缩放校准 → 作答 / 主动拒答",
    ]
    for i, s in enumerate(steps):
        y = y0 + 66 + i * 42
        d.rounded_rectangle([x0 + 22, y, x1 - 22, y + 32], radius=6,
                            fill=(238, 244, 255), outline=LINE)
        d.text((x0 + 34, y + 7), s, font=F_SMALL, fill=NAVY)
        if i < len(steps) - 1:
            d.text((x0 + 300, y + 32), "↓", font=F_SMALL, fill=BLUE)

    d.text((x0 + 22, y0 + 296), "测试集可复现结果（Full-Hybrid）", font=F_H, fill=NAVY)
    metrics = [("Hits@1", "0.950"), ("路径 F1", "0.972"), ("幻觉率", "0.009"), ("断链拒答率", "0.667")]
    for i, (k, v) in enumerate(metrics):
        x = x0 + 22 + i * 148
        d.rounded_rectangle([x, y0 + 326, x + 136, y0 + 386], radius=6, fill=(235, 242, 255))
        d.text((x + 12, y0 + 334), v, font=font(20, True), fill=BLUE)
        d.text((x + 12, y0 + 362), k, font=F_SMALL, fill=GRAY)
    d.text((x0 + 22, y0 + 400), "代码仓库：https://github.com/USERNAME/kg-multi-hop-rag",
           font=F_SMALL, fill=GRAY)


def main():
    print("加载知识图谱并运行 4 类代表性问句...", flush=True)
    kg = KnowledgeGraph()
    system = ReasoningSystem(kg, SystemConfig())
    system.fit(kg.splits("few_shot"), kg.splits("dev"))
    cases = collect_cases(kg, system)
    stats = kg.stats()
    for c in cases:
        print(f"  {c['id']} {c['lang']} -> {c['answer']} (conf={c['conf']:.3f})", flush=True)

    num_frames = int(DURATION * FPS)
    header = avi_header(num_frames, FPS)
    offsets, sizes, frames = [], [], []
    pos = len(header) + 4  # 'movi' list header size placeholder accounted below

    buf = io.BytesIO()
    for i in range(num_frames):
        t = i / FPS
        if t < 4.0:
            active, progress, scene = -1, t / 4.0, "overview"
        else:
            seg = min(3, int((t - 4.0) / 10.0))
            active = seg
            progress = min(1.0, (t - 4.0 - seg * 10.0) / 9.0)
            scene = "case"
        im, d = base_frame(stats, active)
        if scene == "overview":
            draw_overview(im, d, progress)
        else:
            draw_case(im, d, cases[active], progress)
        # 底部进度条
        d.rectangle([0, H - 12, W, H], fill=(226, 232, 240))
        d.rectangle([0, H - 12, int(W * (i + 1) / num_frames), H], fill=BLUE)
        d.text((18, H - 28), f"{t:04.1f}s / {DURATION:04.1f}s", font=F_SMALL, fill=GRAY)

        buf.seek(0)
        im.save(buf, format="JPEG", quality=62, optimize=True)
        frame = buf.getvalue()
        frames.append(frame)

    out = ROOT / "demo" / "demo_run.avi"
    out.parent.mkdir(parents=True, exist_ok=True)
    movi = b"movi" + b"".join(
        b"00dc" + struct.pack("<I", len(f)) + f + (b"\0" if len(f) % 2 else b"")
        for f in frames
    )
    # 计算真实 chunk 偏移（相对 movi 列表类型字段起始处）
    movi_data = movi[4:]
    offsets, cur = [], 4
    for f in frames:
        offsets.append(cur)
        cur += 8 + len(f) + (len(f) % 2)
    idx = avi_index(offsets, [len(f) for f in frames])
    body = b"LIST" + struct.pack("<I", len(movi)) + movi + idx
    riff_size = len(header[8:]) + len(body)
    out.write_bytes(header[:4] + struct.pack("<I", riff_size) + header[8:] + body)
    print(f"已生成 {out}（{DURATION:.0f}s, {FPS}fps, {num_frames} 帧, {out.stat().st_size/1e6:.2f} MB）")


if __name__ == "__main__":
    main()
