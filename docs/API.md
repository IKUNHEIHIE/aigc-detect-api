# AIGC 中文 AI 文本检测 API

- 基础地址：`https://YOUR-DOMAIN`（替换为你的实际部署地址）
- 教程页：`www/index.html`，可托管在同一域名根路径下（页面会自动读取当前访问地址）
- 协议：HTTPS（TLS 1.2/1.3，HTTP 自动 301 跳转）
- 证书：Let's Encrypt，到期 2027-03-12，由 certbot.timer 自动续期
- 鉴权：请求头携带密钥，二选一
  - `Authorization: Bearer <API_KEY>`
  - `X-API-Key: <API_KEY>`
- 文本上限：5000 字符（超出返回 422）
- 请求体上限：64 KB

## POST /v1/detect

请求：

```json
{
  "text": "待检测的中文文本……",
  "sentences": false,
  "aggregation": "eq"
}
```

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| text | string | 是 | 1–5000 字符，不能全为空白 |
| sentences | bool | 否 | 是否返回句级概率，默认 false |
| aggregation | string | 否 | 长文聚合口径 `eq`（等权，默认）/ `len`（字数加权） |

响应 200：

```json
{
  "chars": 118,
  "ai_prob": 0.999933,
  "logit": 9.608778,
  "verdict": "AI特征明显",
  "aggregation": "single",
  "windows": 1,
  "window_probs": [0.9999],
  "sentence_probs": [{"text": "……", "ai_prob": 0.987}],
  "elapsed_ms": 252
}
```

| 字段 | 说明 |
| --- | --- |
| ai_prob | 整篇「像 AI 生成」的概率，0–1 |
| logit | 概率饱和时的区分依据，越大越像 AI |
| verdict | `AI特征明显`(≥0.90) / `疑似AI参与`(0.50–0.90) / `AI特征不明显`(<0.50) |
| aggregation | `single` 单窗；`eq` / `len` 多窗聚合 |
| windows / window_probs | 窗口数与各窗概率（多窗时返回） |
| sentence_probs | 句级概率，仅供参考 |

调用示例：

```bash
curl -sS https://YOUR-DOMAIN/v1/detect \
  -H "Authorization: Bearer $AIGC_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"text":"随着人工智能技术的快速发展，大语言模型展现出了巨大的潜力。","sentences":true}'
```

```python
import requests

resp = requests.post(
    "https://YOUR-DOMAIN/v1/detect",
    headers={"Authorization": "Bearer " + api_key},
    json={"text": text, "sentences": True},
    timeout=120,
)
resp.raise_for_status()
print(resp.json()["ai_prob"], resp.json()["verdict"])
```

## GET /healthz

无需鉴权，用于存活探测：

```json
{"status": "ok", "model_loaded": true}
```

## 错误码

| 状态码 | 含义 | 处理建议 |
| --- | --- | --- |
| 401 | 未携带密钥 | 补 `Authorization: Bearer` 头 |
| 403 | 密钥无效 | 核对密钥 |
| 422 | 参数不合法（如超长、aggregation 取值错误） | 按 `detail` 修正 |
| 429 | 触发限流（单 IP 5 r/s 或并发 3；全站 8 r/s） | 退避重试 |
| 503 | 推理并发占满（排队超 15 秒） | 退避重试 |
| 500 | 服务内部错误 | 重试；持续失败查 `journalctl -u aigc-detect` |

## 运维

```bash
# 启动（前台运行，Ctrl+C 停止）
bash scripts/start.sh

# 自定义监听地址与端口
AID_HOST=0.0.0.0 AID_PORT=8000 bash scripts/start.sh

# 长期运行建议交给 systemd / supervisor / 容器编排管理
```

### 更换 API Key

```bash
# 1. 删除旧配置（内含密钥摘要）
rm .env
# 2. 重新启动，会生成新的 Key 并打印
bash scripts/start.sh
```

或者只改摘要，保留其它配置：

```bash
NEW='你的新密钥'
HASH=$(printf '%s' "$NEW" | python3 -c 'import sys,hashlib;print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())')
sed -i "s|^AID_API_KEY_SHA256=.*|AID_API_KEY_SHA256=$HASH|" .env
```

### 反向代理

本仓库**不包含也不修改**任何反向代理配置。域名、TLS 证书、限流、静态页面托管
（`www/` 目录）请按自己的环境自行配置，本服务默认只监听 `127.0.0.1:8000`。

配置代理时注意两点：

- 透传 `X-Forwarded-For` / `X-Forwarded-Proto`，并让 `AID_TRUSTED_PROXY` 指向代理地址
- 代理层超时不低于 120 秒（长文多窗推理最慢约 0.5 秒，留足余量）；限流请参考下方实测容量
