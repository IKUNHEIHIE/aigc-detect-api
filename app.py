"""中文 AI 生成文本检测 - HTTP API 服务。

鉴权：请求头 Authorization: Bearer <key> 或 X-API-Key: <key>。
服务端只保存密钥的 SHA-256 摘要，比对使用 hmac.compare_digest（常量时间）。
"""
import hashlib
import hmac
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager

import torch
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.environ.get("AID_MODEL_DIR", "model")
KEY_SHA256 = os.environ.get("AID_API_KEY_SHA256", "").strip().lower()
MAX_CHARS = int(os.environ.get("AID_MAX_CHARS", "5000"))
CONCURRENCY = max(1, int(os.environ.get("AID_CONCURRENCY", "2")))
QUEUE_TIMEOUT = max(1, int(os.environ.get("AID_QUEUE_TIMEOUT", "15")))
TORCH_THREADS = max(1, int(os.environ.get("AID_TORCH_THREADS", "1")))
ENABLE_DOCS = os.environ.get("AID_ENABLE_DOCS", "0") == "1"
# 精度模式：bf16 走 CPU AMX/AVX512-BF16 单元，实测长文 3.5x、短文 1.8x，
# 与 fp32 的最大 logit 偏差约 0.04（判决零漂移）。fp32 可随时回退。
DTYPE_REQ = os.environ.get("AID_DTYPE", "bf16").strip().lower()
SENT_BATCH = max(1, int(os.environ.get("AID_SENT_BATCH", "16")))

FULL_WIN, FULL_STRIDE, MAXLEN = 500, 400, 512
VERDICT_LINES = ((0.90, "AI特征明显"), (0.50, "疑似AI参与"), (0.0, "AI特征不明显"))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("aigc-detect")

_state: dict = {"tok": None, "model": None, "bf16": False}
_slots = threading.BoundedSemaphore(CONCURRENCY)


def verdict(prob: float) -> str:
    for threshold, label in VERDICT_LINES:
        if prob >= threshold:
            return label
    return "AI特征不明显"


def build_windows(text: str):
    """每窗 500 字、步长 400（重叠 100 字），尾部不足 30 字的残片丢弃。"""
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


def _infer(enc):
    """统一前向：inference_mode + 可选 bf16 autocast，返回 float32 logits。"""
    with torch.inference_mode():
        if _state["bf16"]:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = _state["model"](**enc).logits
        else:
            logits = _state["model"](**enc).logits
    return logits.float().view(-1)


def forward(text: str):
    enc = _state["tok"](text, return_tensors="pt", truncation=True, max_length=MAXLEN)
    logit = _infer(enc)[0]
    return torch.sigmoid(logit).item(), logit.item()


def forward_many(texts):
    """批量前向。仅用于长度相近的短句（句级概率），长窗批量会因 padding 反而变慢。"""
    out = []
    for i in range(0, len(texts), SENT_BATCH):
        chunk = list(texts[i:i + SENT_BATCH])
        enc = _state["tok"](chunk, return_tensors="pt", truncation=True,
                            max_length=MAXLEN, padding=True)
        out.extend(_infer(enc).tolist())
    return out


def score_long(text: str, how: str):
    segs = build_windows(text)
    if len(segs) <= 1:
        p, lg = forward(text)
        return {"prob": p, "logit": lg, "windows": 1, "mode": "single", "probs": None}
    probs, logits, lens = [], [], []
    for seg in segs:
        p, lg = forward(seg)
        probs.append(p)
        logits.append(lg)
        lens.append(len(seg))
    if how == "len":
        prob = sum(l * p for l, p in zip(lens, probs)) / float(sum(lens))
    else:
        prob = sum(probs) / len(probs)
    return {"prob": prob, "logit": sum(logits) / len(logits),
            "windows": len(segs), "mode": how, "probs": probs}


def split_sentences(text: str):
    parts = re.split(r"(?<=[。！？；\n])", text)
    return [s.strip() for s in parts if len(s.strip()) >= 10]


@asynccontextmanager
async def lifespan(app):
    if not re.fullmatch(r"[0-9a-f]{64}", KEY_SHA256):
        raise RuntimeError("AID_API_KEY_SHA256 未配置或格式非法，拒绝启动")
    torch.set_num_threads(TORCH_THREADS)
    _state["tok"] = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    _state["model"] = model

    bf16_ok = True
    try:
        bf16_ok = bool(torch.cpu._is_avx512_bf16_supported())
    except Exception:
        bf16_ok = False
    _state["bf16"] = (DTYPE_REQ == "bf16") and bf16_ok
    if DTYPE_REQ == "bf16" and not bf16_ok:
        log.warning("本机不支持 AVX512-BF16，已回退 fp32")

    # 预热：首次 autocast 调用含算子选择开销，避免算到第一个用户请求上
    warm = "预热文本，用于加载算子并确定计算路径。"
    _infer(_state["tok"](warm, return_tensors="pt", truncation=True, max_length=MAXLEN))

    log.info("model loaded from %s (dtype=%s, threads=%d, concurrency=%d, max_chars=%d)",
             MODEL_DIR, "bf16" if _state["bf16"] else "fp32",
             TORCH_THREADS, CONCURRENCY, MAX_CHARS)
    yield
    _state.clear()


app = FastAPI(title="AIGC Detect API", version="1.0.0", lifespan=lifespan,
              docs_url="/docs" if ENABLE_DOCS else None,
              redoc_url=None,
              openapi_url="/openapi.json" if ENABLE_DOCS else None)


async def require_key(authorization: str | None = Header(default=None),
                      x_api_key: str | None = Header(default=None)):
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif x_api_key:
        token = x_api_key.strip()
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="missing api key",
                            headers={"WWW-Authenticate": "Bearer"})
    digest = hashlib.sha256(token.encode()).hexdigest()
    if not hmac.compare_digest(digest, KEY_SHA256):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="invalid api key")


class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS,
                      description=f"待检测文本，最长 {MAX_CHARS} 字符")
    sentences: bool = Field(False, description="是否返回句级概率")
    aggregation: str = Field("eq", description="长文聚合口径：eq 等权 / len 字数加权")

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str):
        if not v.strip():
            raise ValueError("text 不能为空白")
        return v

    @field_validator("aggregation")
    @classmethod
    def valid_agg(cls, v: str):
        if v not in ("eq", "len"):
            raise ValueError("aggregation 只能是 eq 或 len")
        return v


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_loaded": _state.get("model") is not None}


@app.post("/v1/detect", dependencies=[Depends(require_key)])
def detect(req: DetectRequest):
    text = req.text.strip()
    if not _slots.acquire(timeout=QUEUE_TIMEOUT):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="service busy, retry later",
                            headers={"Retry-After": "1"})
    started = time.perf_counter()
    try:
        res = score_long(text, req.aggregation)
        body = {
            "chars": len(text),
            "ai_prob": round(res["prob"], 6),
            "logit": round(res["logit"], 6),
            "verdict": verdict(res["prob"]),
            "aggregation": res["mode"],
            "windows": res["windows"],
        }
        if res["probs"] is not None:
            body["window_probs"] = [round(p, 4) for p in res["probs"]]
        if req.sentences:
            sents = split_sentences(text)
            if sents:
                probs = forward_many(sents)
                body["sentence_probs"] = [
                    {"text": s[:60], "ai_prob": round(p, 4)}
                    for s, p in zip(sents, probs)
                ]
            else:
                body["sentence_probs"] = []
        body["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
        return body
    finally:
        _slots.release()


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    """不回显用户正文，只返回字段与原因。"""
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": list(e.get("loc", [])), "msg": e.get("msg", "invalid")}
        for e in exc.errors()
    ]})


@app.exception_handler(Exception)
async def unhandled(request, exc):
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "internal error"})
