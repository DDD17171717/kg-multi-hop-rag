"""Web 演示服务：标准库 http.server 实现，零第三方依赖。

启动：python app.py
访问：http://127.0.0.1:8765
"""
from __future__ import annotations

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import HOST, PORT, FRONTEND_DIR, RESULTS_DIR
from src.graph import KnowledgeGraph
from src.pipeline import ReasoningSystem, SystemConfig
from src.reasoning import _end_dict, _start_dict

# 启动阶段偶发解释器异常时重试，保证演示服务稳定
SYSTEM = None
for _attempt in range(4):
    try:
        KG = KnowledgeGraph()
        SYSTEM = ReasoningSystem(KG, SystemConfig())
        FIT_INFO = SYSTEM.fit(KG.splits("few_shot"), KG.splits("dev"))
        break
    except Exception as exc:  # pragma: no cover
        print(f"init retry {_attempt + 1}: {type(exc).__name__}: {exc}", flush=True)
if SYSTEM is None:
    raise RuntimeError("系统初始化失败，请重新运行 python app.py")


def format_path(path: list[dict], lang: str = "zh") -> list[dict]:
    out = []
    for s in path:
        out.append({
            "from": KG.name(_start_dict(s), lang),
            "rel": s["rel"],
            "to": KG.name(_end_dict(s), lang),
            "conf": s["conf"],
            "direction": s.get("direction", 1),
            "edge_id": s["edge_id"],
        })
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("[HTTP]", fmt % args, flush=True)

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, (FRONTEND_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path.startswith("/static/"):
            name = path[len("/static/"):]
            target = FRONTEND_DIR / name
            if target.is_file() and target.parent.resolve() == FRONTEND_DIR.resolve():
                ctype = "text/css; charset=utf-8" if name.endswith(".css") else "application/javascript; charset=utf-8"
                self._send(200, target.read_bytes(), ctype)
            else:
                self._json({"error": "not found"}, 404)
        elif path == "/api/stats":
            self._json({"stats": KG.stats(), "fit": FIT_INFO})
        elif path == "/api/samples":
            samples = [s for s in KG.splits("test") if s["answerable"]]
            picks = [s for s in samples if s["lang"] == "zh"][:4] + \
                    [s for s in samples if s["lang"] == "en"][:2] + \
                    [s for s in samples if s["lang"] == "lres"][:2] + \
                    [s for s in samples if not s["answerable"]][:2]
            self._json({"samples": [
                {"id": s["id"], "question": s["question"], "lang": s["lang"],
                 "answer": s["answer_text"]} for s in picks]})
        elif path == "/api/metrics":
            p = RESULTS_DIR / "evaluation.json"
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                self._json({"benchmark": data["benchmark"],
                            "configs": [c["metrics"] for c in data["configs"]]})
            else:
                self._json({"configs": []})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except Exception:
            self._json({"error": "无效 JSON"}, 400)
            return
        if path == "/api/ask":
            q = str(payload.get("question", "")).strip()
            lang = str(payload.get("lang", "auto"))
            if lang == "auto":
                lang = "lres" if any(k in q for k in (" ?", "mwandishi", "tuzo", "mahali")) else (
                    "en" if q.lower().startswith("what is") else "zh")
            t0 = time.time()
            r = SYSTEM.answer(q, lang)
            ms = round((time.time() - t0) * 1000, 1)
            self._json({
                "question": q, "lang": lang, "answer": r.answer_text,
                "abstain": r.abstain, "confidence": round(r.confidence, 4),
                "reason": r.reason, "trace": r.trace,
                "paths": [format_path(p, lang) for p in r.paths],
                "candidates": [KG.name(e, "zh") for e in r.candidates],
                "latency_ms": ms,
            })
        else:
            self._json({"error": "not found"}, 404)


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"服务已启动：http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
