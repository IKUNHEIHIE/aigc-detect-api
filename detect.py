#!/usr/bin/env python3
"""晓语·中文 AI 检测 (ronghua/xiaoyu-chinese-ai-detect) 本地 CPU 推理脚本。

输入：中文文本（命令行参数 / 文件 / stdin）
输出：整篇 AI 概率 + 判决 + 句级概率（仅供参考）
"""
import argparse
import json
import os
import re
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

FULL_WIN, FULL_STRIDE, MAXLEN = 500, 400, 512
DEFAULT_MODEL = os.environ.get("AID_MODEL_DIR", "model")

VERDICT = ((0.90, "AI特征明显"), (0.50, "疑似AI参与"), (0.0, "AI特征不明显"))


def verdict(p):
    for thr, label in VERDICT:
        if p >= thr:
            return label
    return "AI特征不明显"


def build_windows(text):
    """每窗 500 字，步长 400（重叠 100 字），丢弃尾部不足 30 字的残片。"""
    segs, i, n = [], 0, len(text)
    while i < n:
        seg = text[i:i + FULL_WIN]
        if len(seg.strip()) < 30:
            break
        segs.append(seg)
        if i + FULL_WIN >= n:
            break
        i += FULL_STRIDE
    return segs


def load(model_dir, threads):
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return tok, model


def forward(text, tok, model):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAXLEN)
    with torch.no_grad():
        logit = model(**enc).logits.float().view(-1)[0]
    return torch.sigmoid(logit).item(), logit.item()


def score_long(text, tok, model, how="eq"):
    segs = build_windows(text)
    if len(segs) <= 1:
        p, lg = forward(text, tok, model)
        return {"prob": p, "logit": lg, "windows": 1, "mode": "single"}
    lens, ps, lgs = [], [], []
    for s in segs:
        p, lg = forward(s, tok, model)
        ps.append(p)
        lgs.append(lg)
        lens.append(len(s))
    if how == "len":
        prob = sum(l * p for l, p in zip(lens, ps)) / float(sum(lens))
    else:
        prob = sum(ps) / len(ps)
    return {"prob": prob, "logit": sum(lgs) / len(lgs), "windows": len(segs),
            "mode": how, "window_probs": [round(p, 4) for p in ps]}


def split_sentences(text):
    parts = re.split(r"(?<=[。！？；\n])", text)
    return [s.strip() for s in parts if len(s.strip()) >= 10]


def main():
    ap = argparse.ArgumentParser(description="中文 AI 生成文本检测（本地 PyTorch CPU）")
    ap.add_argument("text", nargs="?", help="待检测文本；省略则读 --file 或 stdin")
    ap.add_argument("--file", help="从文件读取文本")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--how", default="eq", choices=["eq", "len"],
                    help="长文本聚合口径：eq 等权(默认) / len 字数加权")
    ap.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--sentences", action="store_true", help="同时输出句级概率")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    a = ap.parse_args()

    if a.text:
        text = a.text
    elif a.file:
        with open(a.file, encoding="utf-8") as f:
            text = f.read()
    else:
        text = sys.stdin.read()
    text = text.strip()
    if not text:
        sys.exit("输入文本为空")

    tok, model = load(a.model, a.threads)
    res = score_long(text, tok, model, a.how)

    out = {
        "chars": len(text),
        "ai_prob": round(res["prob"], 6),
        "logit": round(res["logit"], 6),
        "verdict": verdict(res["prob"]),
        "aggregation": res["mode"],
        "windows": res["windows"],
    }
    if "window_probs" in res:
        out["window_probs"] = res["window_probs"]
    if a.sentences:
        out["sentence_probs"] = [
            {"text": s[:40], "ai_prob": round(forward(s, tok, model)[0], 4)}
            for s in split_sentences(text)
        ]

    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    print(f"字数        : {out['chars']}")
    print(f"AI 概率     : {out['ai_prob']:.4%}")
    print(f"logit       : {out['logit']:.4f}")
    print(f"判决        : {out['verdict']}")
    print(f"窗口        : {out['windows']} 个 (聚合={out['aggregation']})")
    for s in out.get("sentence_probs", []):
        print(f"  {s['ai_prob']:.2%}  {s['text']}")


if __name__ == "__main__":
    main()
