#!/usr/bin/env python3
"""抗并发压测：直连后端 127.0.0.1:8000，测量真实推理吞吐与延迟分位。"""
import http.client
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import os
HOST = os.environ.get("AID_BENCH_HOST", "127.0.0.1")
PORT = int(os.environ.get("AID_BENCH_PORT", "8000"))
API_KEY = sys.argv[1] if len(sys.argv) > 1 else ""
_local = threading.local()

SHORT = ("随着人工智能技术的快速发展，大语言模型在各个领域展现出了巨大的潜力。"
         "首先，它能够显著提升工作效率；其次，它可以降低人力成本；最后，它为用户提供了更加智能化的服务体验。")
LONG = SHORT * 8  # 约 960 字，3 个窗口


def conn():
    c = getattr(_local, "c", None)
    if c is None:
        c = http.client.HTTPConnection(HOST, PORT, timeout=180)
        _local.c = c
    return c


def one(text, sentences):
    body = json.dumps({"text": text, "sentences": sentences}).encode()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + API_KEY}
    t0 = time.perf_counter()
    try:
        c = conn()
        c.request("POST", "/v1/detect", body=body, headers=headers)
        r = c.getresponse()
        payload = r.read()
        dt = time.perf_counter() - t0
        if r.status != 200:
            return (r.status, dt, None)
        return (200, dt, json.loads(payload).get("elapsed_ms"))
    except Exception as e:
        try:
            _local.c = None
        except Exception:
            pass
        return ("ERR:" + type(e).__name__, time.perf_counter() - t0, None)


def pct(vals, p):
    if not vals:
        return float("nan")
    k = (len(vals) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def run(name, text, concurrency, total, sentences=False):
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        list(ex.map(lambda _: one(text, sentences), range(min(concurrency, total))))  # 预热
    lat, srv, codes = [], [], {}
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for st, dt, el in ex.map(lambda _: one(text, sentences), range(total)):
            lat.append(dt)
            if isinstance(st, int) and st != 200:
                codes[st] = codes.get(st, 0) + 1
            elif not isinstance(st, int):
                codes[st] = codes.get(st, 0) + 1
            if el is not None:
                srv.append(el)
    wall = time.perf_counter() - t0
    lat.sort()
    ok = len(lat) - sum(codes.values())
    print(f"{name:<26} C={concurrency:<3} n={total:<3} ok={ok:<3} "
          f"rps={total / wall:5.2f} "
          f"p50={pct(lat, .50) * 1000:6.0f}ms p90={pct(lat, .90) * 1000:6.0f}ms "
          f"p95={pct(lat, .95) * 1000:6.0f}ms p99={pct(lat, .99) * 1000:6.0f}ms "
          f"max={lat[-1] * 1000:6.0f}ms "
          f"srv_p95={(pct(sorted(srv), .95) if srv else 0):5.0f}ms "
          f"err={codes if codes else 0}", flush=True)
    return total / wall


if __name__ == "__main__":
    if not API_KEY:
        sys.exit("usage: bench.py <api_key> [quick|full]")
    quick = (len(sys.argv) > 2 and sys.argv[2] == "quick")
    print("=== 短文本 (118 字, 单窗) ===")
    for c in ((1, 2, 4) if quick else (1, 2, 4, 8, 16)):
        run("short", SHORT, c, 40)
    print("\n=== 长文本 (960 字, 3 窗) ===")
    for c in ((1, 2) if quick else (1, 2, 4, 8)):
        run("long", LONG, c, 24)
