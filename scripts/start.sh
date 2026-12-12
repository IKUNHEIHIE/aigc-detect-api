#!/usr/bin/env bash
# 一键启动：虚拟环境 -> 依赖 -> 模型 -> API Key -> 启动服务
#
# 本脚本只负责启动本进程。
# 反向代理（nginx / Caddy / 云负载均衡）、域名、TLS 证书、限流策略
# 全部由使用者自行配置，脚本不做任何涉及反向代理的改动。
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"
VENV="$ROOT/.venv"
ENV_FILE="$ROOT/.env"

HOST="${AID_HOST:-127.0.0.1}"
PORT="${AID_PORT:-8000}"
WORKERS="${AID_WORKERS:-1}"

say()  { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[!]\033[0m %s\n' "$*"; }

# ---------- 0. 前置检查 ----------
command -v python3 >/dev/null 2>&1 || { echo "缺少 python3，请先安装（Debian/Ubuntu: apt install python3 python3-venv）"; exit 1; }
PYV="$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])')"
python3 -c 'import sys;sys.exit(0 if sys.version_info>=(3,9) else 1)' || { echo "需要 Python 3.9+，当前 $PYV"; exit 1; }

# ---------- 1. 虚拟环境 ----------
if [ ! -d "$VENV" ]; then
  say "创建虚拟环境 .venv ..."
  if ! python3 -m venv "$VENV" 2>/dev/null; then
    warn "创建失败。Debian/Ubuntu 需要： sudo apt install python3-venv"
    exit 1
  fi
fi
PY="$VENV/bin/python"

# ---------- 2. 依赖 ----------
if [ ! -f "$VENV/.deps-ok" ]; then
  say "安装依赖（首次需下载 PyTorch CPU 版，约 200-300 MB，请耐心等待）..."
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q -r "$ROOT/requirements.txt"
  touch "$VENV/.deps-ok"
  say "依赖安装完成"
else
  say "依赖已就绪"
fi

# ---------- 3. 模型 ----------
if [ ! -f "${AID_MODEL_DIR:-$ROOT/model}/model.safetensors" ]; then
  say "未找到模型权重，开始下载 ..."
  AID_MODEL_DIR="${AID_MODEL_DIR:-$ROOT/model}" bash "$ROOT/scripts/download-model.sh"
else
  say "模型已就绪"
fi

# ---------- 4. 配置与 API Key ----------
if [ ! -f "$ENV_FILE" ]; then
  say "首次运行，生成配置与 API Key ..."
  KEY="$("$PY" -c 'import secrets;print(secrets.token_hex(32))')"
  HASH="$(printf '%s' "$KEY" | "$PY" -c 'import sys,hashlib;print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())')"

  cat > "$ENV_FILE" <<ENVEOF
AID_MODEL_DIR=${AID_MODEL_DIR:-$ROOT/model}
AID_API_KEY_SHA256=$HASH
AID_MAX_CHARS=5000
AID_CONCURRENCY=1
AID_TORCH_THREADS=1
AID_DTYPE=bf16
AID_SENT_BATCH=16
AID_QUEUE_TIMEOUT=15
AID_ENABLE_DOCS=0
ENVEOF
  chmod 600 "$ENV_FILE"

  echo
  echo "════════════════════════════════════════════════════════════"
  echo "  已生成 API Key，请立即保存（服务端只保存其 SHA-256 摘要，"
  echo "  此明文不会再显示，丢失后只能重新生成）："
  echo
  echo "      $KEY"
  echo
  echo "  测试："
  echo "      curl http://$HOST:$PORT/healthz"
  echo "      curl http://$HOST:$PORT/v1/detect \\"
  echo "        -H 'Authorization: Bearer $KEY' \\"
  echo "        -H 'Content-Type: application/json' \\"
  echo "        -d '{\"text\":\"随着人工智能技术的快速发展，大语言模型展现出巨大潜力。\"}'"
  echo "════════════════════════════════════════════════════════════"
  echo
else
  say "已有配置 $ENV_FILE（如需更换密钥，删除该文件后重新启动）"
fi

# ---------- 5. 启动 ----------
set -a
# shellcheck disable=SC1090
. "$ENV_FILE"
set +a

say "启动服务：http://$HOST:$PORT   （Ctrl+C 停止）"
say "教程页与 API 同源，可用任意静态服务器托管 www/ 目录"
exec "$VENV/bin/uvicorn" app:app \
  --host "$HOST" --port "$PORT" \
  --workers "$WORKERS" \
  --proxy-headers \
  --forwarded-allow-ips "${AID_TRUSTED_PROXY:-127.0.0.1}"
