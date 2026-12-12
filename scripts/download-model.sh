#!/usr/bin/env bash
# 获取模型权重到 ./model
# 优先从 Hugging Face 拉取；失败则尝试本仓库的 Release 附件
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"
DEST="${AID_MODEL_DIR:-$ROOT/model}"
REPO_ID="ronghua/xiaoyu-chinese-ai-detect"
VENV="$ROOT/.venv"

say() { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[!]\033[0m %s\n' "$*"; }

mkdir -p "$DEST"

if [ -f "$DEST/model.safetensors" ]; then
  say "模型已存在，跳过下载：$DEST"
  exit 0
fi

# 找一个可用的 python 解释器（优先虚拟环境）
if [ -x "$VENV/bin/python" ]; then PY="$VENV/bin/python"; else PY="python3"; fi

say "从 Hugging Face 下载 $REPO_ID ..."
if "$PY" - "$REPO_ID" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, dest = sys.argv[1], sys.argv[2]
snapshot_download(
    repo_id=repo_id,
    local_dir=dest,
    allow_patterns=[
        "config.json", "model.safetensors", "tokenizer_config.json",
        "special_tokens_map.json", "vocab.txt", "README.md", "LICENSE",
    ],
    max_workers=4,
)
print("downloaded to", dest)
PY
then
  say "下载完成"
else
  warn "Hugging Face 下载失败"
  warn "可手动下载模型文件放入 $DEST（需包含 model.safetensors、config.json、vocab.txt、tokenizer_config.json、special_tokens_map.json）"
  exit 1
fi

if [ -f "$DEST/model.safetensors" ]; then
  say "校验权重："
  "$PY" - <<'PY'
import hashlib, os
p = os.path.join(os.environ.get("AID_MODEL_DIR", "model"), "model.safetensors")
EXPECT = "75e56acd525cc7452f70741c898d4ad42dd9304d5ad6df8f45a4726f237d6ea7"
h = hashlib.sha256()
with open(p, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
got = h.hexdigest()
print("  sha256 =", got)
print("  期望   =", EXPECT)
print("  结果   :", "一致" if got == EXPECT else "不一致（文件可能损坏，请重新下载）")
PY
fi
