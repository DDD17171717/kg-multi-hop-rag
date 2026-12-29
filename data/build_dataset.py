"""确定性生成自建多语言低资源多跳推理基准 benchmark.json。

设计原则（避免虚构公开数据集结果）：
1. 本基准为完全自建的受控合成基准，不冒充 MetaQA / WebQSP 等公开数据集；
2. 知识图谱满足“关系 1:1 匹配”约束（同一实体在同一关系上最多一条边），
   保证每个多跳问题的证据路径唯一，便于自动评测路径 F1；
3. 低资源语言 L-res 通过汉语拼音的音译变形模拟：仅 25% 实体在图谱索引中
   登记 L-res 别名，且 L-res 关系功能词覆盖稀疏，用于模拟低资源场景下的
   词汇失配与跨语言检索困难；
4. 测试集包含 30 条“断链不可回答”样本，用于评测幻觉抑制与拒答能力。

运行：python data/build_dataset.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 20261229
OUT = Path(__file__).resolve().parent / "benchmark.json"

SURNAMES = [
    ("张", "Zhang"), ("王", "Wang"), ("李", "Li"), ("刘", "Liu"), ("陈", "Chen"),
    ("杨", "Yang"), ("赵", "Zhao"), ("黄", "Huang"), ("周", "Zhou"), ("吴", "Wu"),
    ("徐", "Xu"), ("孙", "Sun"), ("马", "Ma"), ("朱", "Zhu"), ("胡", "Hu"),
    ("林", "Lin"), ("郭", "Guo"), ("何", "He"), ("高", "Gao"), ("罗", "Luo"),
]
GIVEN = [
    ("伟", "Wei"), ("芳", "Fang"), ("明", "Ming"), ("静", "Jing"), ("磊", "Lei"),
    ("洋", "Yang"), ("勇", "Yong"), ("杰", "Jie"), ("涛", "Tao"), ("超", "Chao"),
    ("文博", "Wenbo"), ("思远", "Siyuan"), ("嘉宁", "Jianing"), ("子涵", "Zihan"),
    ("雨桐", "Yutong"), ("浩然", "Haoran"), ("书瑶", "Shuyao"), ("晨曦", "Chenxi"),
    ("若溪", "Ruoxi"), ("知行", "Zhixing"), ("承宇", "Chengyu"), ("安澜", "Anlan"),
    ("望舒", "Wangshu"), ("清和", "Qinghe"), ("致远", "Zhiyuan"), ("景明", "Jingming"),
]
ORG_PREFIX = [
    ("北京", "Beijing"), ("上海", "Shanghai"), ("广州", "Guangzhou"), ("深圳", "Shenzhen"),
    ("杭州", "Hangzhou"), ("南京", "Nanjing"), ("武汉", "Wuhan"), ("成都", "Chengdu"),
    ("西安", "Xian"), ("厦门", "Xiamen"), ("青岛", "Qingdao"), ("苏州", "Suzhou"),
]
ORG_CORE = [
    ("智能计算研究院", "Institute of Intelligent Computing"),
    ("数据科学中心", "Data Science Center"),
    ("人工智能实验室", "Artificial Intelligence Laboratory"),
    ("信息工程学院", "School of Information Engineering"),
    ("知识工程研究所", "Institute of Knowledge Engineering"),
    ("前沿技术公司", "Advanced Technology Company"),
    ("数字人文中心", "Digital Humanities Center"),
    ("交叉创新平台", "Interdisciplinary Innovation Platform"),
]
WORK_ADJ = [
    ("星河", "Star River"), ("青岚", "Blue Mist"), ("云起", "Rising Cloud"),
    ("墨韵", "Ink Rhyme"), ("远山", "Distant Mountain"), ("晨光", "Morning Light"),
    ("回声", "Echo"), ("潮汐", "Tide"), ("微光", "Glimmer"), ("长风", "Long Wind"),
]
WORK_NOUN = [
    ("笔记", "Notes"), ("图鉴", "Atlas"), ("算法导论", "Introduction to Algorithms"),
    ("札记", "Essays"), ("手记", "Sketchbook"), ("通史", "General History"),
    ("方法论", "Methodology"), ("文集", "Collected Works"), ("语料", "Corpus"),
    ("考证", "Textual Research"),
]
LOCATIONS = [
    ("北京", "Beijing"), ("上海", "Shanghai"), ("广州", "Guangzhou"), ("深圳", "Shenzhen"),
    ("杭州", "Hangzhou"), ("南京", "Nanjing"), ("武汉", "Wuhan"), ("成都", "Chengdu"),
    ("西安", "Xian"), ("厦门", "Xiamen"), ("青岛", "Qingdao"), ("苏州", "Suzhou"),
    ("香港", "Hong Kong, China"), ("澳门", "Macao, China"), ("台北", "Taipei, China"),
]
EVENT_TOPIC = [
    ("人工智能", "Artificial Intelligence"), ("知识图谱", "Knowledge Graph"),
    ("自然语言处理", "Natural Language Processing"), ("机器翻译", "Machine Translation"),
    ("智能计算", "Intelligent Computing"), ("数据工程", "Data Engineering"),
]
EVENT_TYPE = [("国际会议", "International Conference"), ("学术论坛", "Academic Forum"), ("研讨会", "Symposium")]
CONCEPTS = [
    ("卓越研究奖", "Excellence Research Award"), ("青年创新奖", "Young Innovation Award"),
    ("最佳论文奖", "Best Paper Award"), ("杰出贡献奖", "Distinguished Contribution Award"),
    ("跨学科成果奖", "Interdisciplinary Achievement Award"), ("开源实践奖", "Open Source Practice Award"),
]

# 关系定义：nominal 用于自然语言问句生成；keywords 用于语义引导器识别关系
RELATIONS = {
    "author_of": {
        "nominal": {"zh": "作者", "en": "author", "lres": "mwandishi"},
        "keywords": ["作者", "撰写", "创作", "author", "wrote", "written", "mwandishi"],
        "dom": "Person", "ran": "Work",
    },
    "works_at": {
        "nominal": {"zh": "任职机构", "en": "workplace", "lres": "mahali pa kazi"},
        "keywords": ["任职", "工作于", "就职", "任职机构", "work", "workplace", "employed", "kazi"],
        "dom": "Person", "ran": "Organization",
    },
    "member_of": {
        "nominal": {"zh": "所属组织", "en": "membership", "lres": "uwanachama"},
        "keywords": ["成员", "所属", "加入", "member", "joined", "wanachama"],
        "dom": "Person", "ran": "Organization",
    },
    "founded_by": {
        "nominal": {"zh": "创办者", "en": "founder", "lres": "mwanzilishi"},
        "keywords": ["创办", "创立", "发起", "founder", "founded", "mwanzilishi"],
        "dom": "Organization", "ran": "Person",
    },
    "published_by": {
        "nominal": {"zh": "出版机构", "en": "publisher", "lres": "mchapishaji"},
        "keywords": ["出版", "发行", "出版机构", "publish", "publisher", "mchapishaji"],
        "dom": "Work", "ran": "Organization",
    },
    "located_in": {
        "nominal": {"zh": "所在地", "en": "location", "lres": "mahali"},
        "keywords": ["位于", "所在地", "举办地", "located", "location", "based", "mahali"],
        "dom": "Organization", "dom_types": ["Organization", "Event"], "ran": "Location",
    },
    "part_of": {
        "nominal": {"zh": "上级归属", "en": "parent region", "lres": "mkoa"},
        "keywords": ["隶属", "上级归属", "属于", "part of", "region", "mkoa"],
        "dom": "Location", "ran": "Location",
    },
    "awarded": {
        "nominal": {"zh": "所获奖项", "en": "award", "lres": "tuzo"},
        "keywords": ["获奖", "奖项", "所获奖项", "award", "prize", "tuzo"],
        "dom": "Person", "ran": "Concept",
    },
    "influenced_by": {
        "nominal": {"zh": "学术影响来源", "en": "influence", "lres": "ushawishi"},
        "keywords": ["影响", "启发", "师承", "influenced", "inspired", "ushawishi", "usawishi"],
        "dom": "Person", "ran": "Person",
    },
    "participated_in": {
        "nominal": {"zh": "参与活动", "en": "event", "lres": "tukio"},
        "keywords": ["参加", "参与", "活动", "participated", "attended", "event", "tukio"],
        "dom": "Person", "ran": "Event",
    },
}

# 合法多跳链模板：(起始类型, [(关系, 方向), ...])
# 方向 +1 表示沿 dom->ran，-1 表示沿 ran->dom
CHAIN_TEMPLATES = [
    (2, "Work", [("author_of", -1), ("works_at", 1)]),
    (2, "Work", [("author_of", -1), ("awarded", 1)]),
    (2, "Work", [("author_of", -1), ("participated_in", 1)]),
    (2, "Work", [("published_by", 1), ("located_in", 1)]),
    (2, "Person", [("works_at", 1), ("located_in", 1)]),
    (2, "Person", [("member_of", 1), ("founded_by", 1)]),
    (2, "Event", [("participated_in", -1), ("works_at", 1)]),
    (2, "Organization", [("founded_by", 1), ("influenced_by", 1)]),
    (3, "Work", [("author_of", -1), ("works_at", 1), ("located_in", 1)]),
    (3, "Work", [("author_of", -1), ("participated_in", 1), ("located_in", 1)]),
    (3, "Person", [("works_at", 1), ("located_in", 1), ("part_of", 1)]),
    (3, "Work", [("published_by", 1), ("founded_by", 1), ("awarded", 1)]),
    (3, "Organization", [("founded_by", 1), ("member_of", 1), ("located_in", 1)]),
    (3, "Event", [("participated_in", -1), ("influenced_by", 1), ("works_at", 1)]),
]

LOW_RESOURCE_ALIAS_RATE = 0.25  # 仅 25% 实体在图谱中登记 L-res 别名


def lres_romanize(pinyin: str) -> str:
    """由拼音生成低资源语言音译别名（保留部分共享 n-gram 供对比检索学习）。"""
    repl = {
        "zh": "z", "ch": "c", "sh": "s", "q": "k", "x": "s",
        "ang": "an", "ing": "in", "eng": "en", "ong": "on",
    }
    s = pinyin.lower()
    for k, v in repl.items():
        s = s.replace(k, v)
    return s.capitalize()


def make_entity(kind: str, rng: random.Random, suffix: str = "") -> dict:
    if kind == "Person":
        sn, sp = rng.choice(SURNAMES)
        gn, gp = rng.choice(GIVEN)
        zh, en = sn + gn, f"{sp} {gp}"
        lres = f"{lres_romanize(sp)} {lres_romanize(gp)}"
    elif kind == "Organization":
        pn, pp = rng.choice(ORG_PREFIX)
        cn, cp = rng.choice(ORG_CORE)
        zh, en = pn + cn, f"{pp} {cp}"
        lres = f"{lres_romanize(pp)} {cp.lower().split()[0]}"
    elif kind == "Work":
        an, ap = rng.choice(WORK_ADJ)
        nn, np_ = rng.choice(WORK_NOUN)
        zh, en = f"《{an}{nn}》", f"{ap} {np_}"
        lres = f"{lres_romanize(ap)} {np_.lower().split()[0]}"
    elif kind == "Location":
        zh, en = rng.choice(LOCATIONS)
        lres = lres_romanize(en.split()[0])
    elif kind == "Event":
        tn, tp = rng.choice(EVENT_TOPIC)
        yn, yp = rng.choice(EVENT_TYPE)
        year = rng.randint(2015, 2025)
        zh, en = f"{year}年{tn}{yn}", f"{year} {tp} on {tp}"
        lres = f"{year} {lres_romanize(tp.split()[0])}"
    elif kind == "Concept":
        zh, en = rng.choice(CONCEPTS)
        lres = lres_romanize(en.split()[0])
    else:
        raise ValueError(kind)
    if suffix:
        zh = f"{zh}（{suffix}）"
        en = f"{en} #{suffix}"
        lres = f"{lres} {suffix}"
    return {"type": kind, "zh": zh, "en": en, "lres": lres}


def step_source_types(rel: str, direction: int) -> list[str]:
    r = RELATIONS[rel]
    return [r["ran"]] if direction == -1 else r.get("dom_types", [r["dom"]])


def step_target_type(rel: str, direction: int) -> str:
    r = RELATIONS[rel]
    return r["dom"] if direction == -1 else r["ran"]


def edge_key(a: str, b: str, rel: str) -> tuple[str, str, str]:
    return (a, b, rel)


def build() -> dict:
    rng = random.Random(SEED)
    entities: dict[str, dict] = {}
    used_surface: set[tuple[str, str]] = set()

    def new_entity(kind: str) -> str:
        for attempt in range(1200):
            suffix = "" if attempt < 120 else str(attempt // 120 + 1)
            e = make_entity(kind, rng, suffix)
            key = (e["zh"], e["en"])
            if key not in used_surface:
                used_surface.add(key)
                eid = f"E{len(entities):04d}"
                entities[eid] = e
                return eid
        raise RuntimeError("cannot create unique entity")

    # 边集合：保证关系 1:1 匹配（同一关系每个实体最多一条入边/出边）
    edges: dict[str, dict] = {}
    out_rel: dict[tuple[str, str], str] = {}
    in_rel: dict[tuple[str, str], str] = {}

    def add_edge(a: str, b: str, rel: str, confidence: float) -> bool:
        if (a, rel) in out_rel or (b, rel) in in_rel:
            return False
        eid = f"R{len(edges):04d}"
        edges[eid] = {"subj": a, "rel": rel, "obj": b, "conf": round(confidence, 3)}
        out_rel[(a, rel)] = eid
        in_rel[(b, rel)] = eid
        return True

    def traverse(start: str, steps: list[tuple[str, int]]) -> tuple[str | None, list[dict]]:
        cur = start
        path = []
        for rel, direction in steps:
            if direction == 1:
                eid = out_rel.get((cur, rel))
                if eid is None:
                    return None, []
                e = edges[eid]
                nxt = e["obj"]
            else:
                eid = in_rel.get((cur, rel))
                if eid is None:
                    return None, []
                e = edges[eid]
                nxt = e["subj"]
            path.append({"edge_id": eid, "subj": e["subj"], "rel": rel, "obj": e["obj"]})
            cur = nxt
        return cur, path

    # 生成 168 条唯一多跳链（96 条 2-hop + 72 条 3-hop）
    chains = []
    for i in range(168):
        hops, start_type, steps = CHAIN_TEMPLATES[i % len(CHAIN_TEMPLATES)]
        cur_type = start_type
        nodes = [new_entity(cur_type)]
        for rel, direction in steps:
            assert cur_type in step_source_types(rel, direction), (rel, direction, cur_type)
            nxt_type = step_target_type(rel, direction)
            nodes.append(new_entity(nxt_type))
            cur_type = nxt_type
        for k, (rel, direction) in enumerate(steps):
            subj, obj = (nodes[k + 1], nodes[k]) if direction == -1 else (nodes[k], nodes[k + 1])
            assert add_edge(subj, obj, rel, rng.uniform(0.76, 0.98))
        answer, path = traverse(nodes[0], steps)
        assert answer == nodes[-1] and len(path) == hops
        chains.append({"id": f"C{i:03d}", "hops": hops, "start": nodes[0], "answer": answer,
                       "steps": steps, "gold_path": path, "lang": None})

    # 添加干扰边，同时保证每条已生成问题的证据路径唯一
    all_eids = list(entities)
    attempts = 0
    added = 0
    while added < 360 and attempts < 6000:
        attempts += 1
        rel = rng.choice(list(RELATIONS))
        r = RELATIONS[rel]
        a = rng.choice(all_eids)
        if entities[a]["type"] not in r.get("dom_types", [r["dom"]]) or (a, rel) in out_rel:
            continue
        b = rng.choice(all_eids)
        if entities[b]["type"] != r["ran"] or (b, rel) in in_rel or a == b:
            continue
        if not add_edge(a, b, rel, rng.uniform(0.70, 0.95)):
            continue
        # 检查不会为任何现有链制造第二条同关系序列路径
        conflict = False
        for c in chains:
            ans, _ = traverse(c["start"], c["steps"])
            if ans != c["answer"]:
                conflict = True
                break
        if conflict:
            del edges[out_rel.pop((a, rel))]
            in_rel.pop((b, rel))
        else:
            added += 1

    # 为实体登记 L-res 别名（仅 25% 覆盖；问题起始实体总是登记）
    lang_plan = []
    for i, c in enumerate(chains):
        lang = "zh" if i % 4 in (0, 1) else ("en" if i % 4 == 2 else "lres")
        c["lang"] = lang
        lang_plan.append(lang)
    start_entities = {c["start"] for c in chains if c["lang"] == "lres"}
    for eid, e in entities.items():
        e["has_lres_alias"] = (eid in start_entities) or (rng.random() < LOW_RESOURCE_ALIAS_RATE)

    def question_text(c: dict, lang: str) -> str:
        start = entities[c["start"]]
        surface = start[lang] if lang in ("zh", "en") else start["lres"]
        phrases = [RELATIONS[rel]["nominal"][lang] for rel, _ in c["steps"]]
        if lang == "zh":
            return f"{surface}" + "".join("的" + p for p in phrases) + "是什么？"
        if lang == "en":
            tail = " of ".join(reversed(phrases))
            return f"What is the {tail} of {surface}?"
        # 低资源语言：仅保留功能词与关系词，词序简化，关系词覆盖稀疏
        return f"{surface} " + " ".join(phrases) + " ?"

    # 构造问答样本
    samples = []
    for c in chains:
        samples.append({
            "id": f"Q{c['id']}",
            "question": question_text(c, c["lang"]),
            "lang": c["lang"],
            "hops": c["hops"],
            "seed_entity": c["start"],
            "answer": c["answer"],
            "answer_text": entities[c["answer"]]["zh"],
            "gold_path": c["gold_path"],
            "rel_seq": [rel for rel, _ in c["steps"]],
            "answerable": True,
        })

    # 构建 30 条不可回答样本：假设答案链最后一条边缺失，提出相同问题
    # 图谱本身保持完整；样本层携带 removed_edges，评测/推理时视图中临时屏蔽该边。
    rng.shuffle(chains)
    unanswerable = 0
    for c in chains:
        if unanswerable >= 30:
            break
        last_step = c["gold_path"][-1]
        last_edge = last_step["edge_id"]
        e = edges[last_edge]
        # 临时移除并确认无替代路径
        out_rel.pop((e["subj"], e["rel"]), None)
        in_rel.pop((e["obj"], e["rel"]), None)
        ans, _ = traverse(c["start"], c["steps"])
        out_rel[(e["subj"], e["rel"])] = last_edge
        in_rel[(e["obj"], e["rel"])] = last_edge
        if ans is not None:
            continue
        samples.append({
            "id": f"U{unanswerable:03d}",
            "question": question_text(c, c["lang"]),
            "lang": c["lang"],
            "hops": c["hops"],
            "seed_entity": c["start"],
            "answer": None,
            "answer_text": None,
            "gold_path": [],
            "rel_seq": [rel for rel, _ in c["steps"]],
            "answerable": False,
            "removed_edges": [last_edge],
        })
        unanswerable += 1

    # 划分：few-shot 24 / dev 24 / test 其余
    rng.shuffle(samples)
    answerable = [s for s in samples if s["answerable"]]
    unans = [s for s in samples if not s["answerable"]]
    few_shot = answerable[:24]
    dev = answerable[24:48]
    test = answerable[48:] + unans
    for s in few_shot:
        s["split"] = "few_shot"
    for s in dev:
        s["split"] = "dev"
    for s in test:
        s["split"] = "test"

    benchmark = {
        "meta": {
            "name": "LR-KG-MH (Low-Resource Multilingual Multi-Hop KG Benchmark)",
            "seed": SEED,
            "description": "自建受控多语言低资源多跳知识图谱基准；含不可回答样本用于幻觉抑制评测",
            "low_resource_alias_rate": LOW_RESOURCE_ALIAS_RATE,
            "relation_1to1": True,
        },
        "relations": RELATIONS,
        "entities": entities,
        "edges": edges,
        "samples": samples,
    }
    OUT.write_text(json.dumps(benchmark, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT}: {len(entities)} entities, {len(edges)} edges, "
          f"{len(answerable)} answerable + {len(unans)} unanswerable questions")


if __name__ == "__main__":
    build()
