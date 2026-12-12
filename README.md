# 晓语 · 中文 AI 文本检测 API

把 [ronghua/xiaoyu-chinese-ai-detect](https://huggingface.co/ronghua/xiaoyu-chinese-ai-detect)
封装成可直接对外提供服务的 HTTP 接口，附带一键启动脚本、压测工具和一份开箱即用的**网页版接入教程**。

输入一段中文文本，返回整篇「像 AI 生成」的概率、三档判决，以及可选的句级概率。纯 CPU 推理。

```
POST /v1/detect   →   {"ai_prob": 0.9999, "verdict": "AI特征明显", ...}
```

---

## 特性

- **一键启动**：`bash scripts/start.sh`，自动建虚拟环境、装依赖、拉模型、生成 API Key、起服务
- **密钥鉴权**：服务端只保存密钥的 SHA-256 摘要，常量时间比对，明文不落盘
- **长文本切窗**：超过 500 字自动滑窗（500 字/窗、步长 400），支持 `eq` / `len` 两种聚合口径
- **句级概率**：`sentences: true` 时批量前向，5 句仅需 1 次计算
- **bf16 加速**：支持 AMX / AVX512-BF16 的 CPU 上自动启用，实测快约 2.7 倍，判决零漂移
- **自带压测工具**：`bench.py` 直接测出你机器的真实容量，避免拍脑袋设限流
- **网页教程**：`www/index.html` 单文件，含在线调试面板，自动读取当前访问地址
- **不碰反向代理**：仓库内的脚本只启动服务进程，域名 / TLS / 限流 / 静态托管由你自己配置

## 实测性能

在 1 物理核 + 超线程（Xeon 8488C，支持 AMX）的机器上测得：

| 文本长度 | 窗口数 | 吞吐 | p50 延迟 | p95 延迟 |
| --- | --- | --- | --- | --- |
| 118 字 | 1 | 10.9 次/秒 | 91 ms | 99 ms |
| 472 字 | 1 | 5.4 次/秒 | 183 ms | 196 ms |
| 960 字 | 3 | 2.3 次/秒 | 438 ms | 459 ms |

换算成字符吞吐是 **1300–2500 字/秒**。吞吐由字符量决定，不是请求次数。

fp32 与 bf16 的对比（同一台机器）：

| 文本 | fp32 | bf16 | 提升 |
| --- | --- | --- | --- |
| 118 字 | 176 ms | 96 ms | 1.8× |
| 334 字 | 544 ms | 179 ms | 3.0× |
| 512 字 | 860 ms | 246 ms | 3.5× |

## 快速开始

需要 Python 3.9+ 与 git；Linux / macOS 均可，Windows 建议用 WSL。

```bash
git clone https://github.com/IKUNHEIHIE/aigc-detect-api.git
cd aigc-detect-api
bash scripts/start.sh
```

首次运行会依次完成：创建 `.venv` → 安装 PyTorch CPU 版等依赖（约 200–300 MB）→
下载模型权重（390 MiB）→ 生成配置与 API Key → 启动服务。

启动成功后会打印类似内容，**请立即保存这个 Key**（服务端只存摘要，明文不会再次显示）：

```
════════════════════════════════════════════════════════════
  已生成 API Key，请立即保存 ...
      a1b2c3d4e5f6...（64 位十六进制）
════════════════════════════════════════════════════════════
```

验证：

```bash
curl http://127.0.0.1:8000/healthz
# {"status":"ok","model_loaded":true}

curl http://127.0.0.1:8000/v1/detect \
  -H "Authorization: Bearer 你的KEY" \
  -H "Content-Type: application/json" \
  -d '{"text":"随着人工智能技术的快速发展，大语言模型在各个领域展现出了巨大的潜力。"}'
```

## 目录结构

```
.
├── app.py                    # FastAPI 服务（鉴权、切窗、聚合、批处理）
├── detect.py                 # 命令行单条检测
├── bench.py                  # 并发压测工具
├── requirements.txt          # 依赖（PyTorch 走 CPU 索引）
├── api.env.example           # 配置模板（复制为 .env）
├── scripts/
│   ├── start.sh              # 一键启动
│   └── download-model.sh     # 下载 + 校验模型权重
├── www/
│   └── index.html            # 网页版接入教程（含在线调试）
├── docs/
│   └── API.md                # 接口文档（参数、错误码、容量）
└── model/                    # 模型权重（自动下载，已被 .gitignore 忽略）
```

## 接口

| 方法 | 路径 | 鉴权 | 说明 |
| --- | --- | --- | --- |
| POST | `/v1/detect` | 需要 | 提交文本，返回 AI 概率与判决 |
| GET | `/healthz` | 不需要 | 存活探测与模型加载状态 |

请求体：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `text` | string | 是 | 1–5000 字符，不能全为空白 |
| `sentences` | bool | 否 | 是否返回句级概率，默认 `false` |
| `aggregation` | string | 否 | 长文聚合口径 `eq`（等权，默认）/ `len`（字数加权） |

鉴权两种写法任选其一：

```
Authorization: Bearer <API_KEY>
X-API-Key: <API_KEY>
```

响应：

```json
{
  "chars": 104,
  "ai_prob": 0.99993,
  "logit": 9.5625,
  "verdict": "AI特征明显",
  "aggregation": "single",
  "windows": 1,
  "sentence_probs": [{"text": "...", "ai_prob": 0.987}],
  "elapsed_ms": 112
}
```

判决阈值（请直接使用 `verdict` 字段，不要自行另设阈值）：

| AI 概率 | 判决 |
| --- | --- |
| ≥ 0.90 | AI特征明显 |
| 0.50 – 0.90 | 疑似AI参与 |
| < 0.50 | AI特征不明显 |

完整参数、错误码、容量说明见 [docs/API.md](docs/API.md)。

## 网页教程页

`www/index.html` 是单文件静态页面，包含接口说明、多语言示例和**在线调试面板**
（填入 Key 即可真实发起请求，Key 只存在页面内存中）。

页面会自动把源码里的占位域名 `https://YOUR-DOMAIN` 替换成当前访问地址，
因此托管在任何域名下都能正常工作。

**服务本身不托管静态页面。** 把它挂到你的域名根路径下，由你自己的
Web 服务器 / 反向代理 / 对象存储完成即可，例如让代理把 `/` 指向 `www/` 目录、
把 `/v1/` 与 `/healthz` 转发到 `127.0.0.1:8000`。

## 部署说明

### 长期运行

`start.sh` 以前台方式启动，适合试跑。生产环境建议交给 systemd、supervisor 或容器编排。

### 反向代理与限流

**本仓库不包含任何反向代理配置，脚本也不会修改系统服务。** 域名解析、TLS 证书、
限流、静态资源托管都请在你的环境里自行完成。

给代理层留两个注意点：

- 透传 `X-Forwarded-For` / `X-Forwarded-Proto`，并把 `AID_TRUSTED_PROXY` 设为代理地址
- 代理超时不低于 120 秒

限流取值建议先用 `bench.py` 测出本机容量，再按 **容量的 45% 左右** 设定单 IP 速率：

```bash
# 直连后端压测（绕过代理，测真实推理能力）
python .venv/bin/python bench.py 你的KEY
# 或对已部署的域名压测
AID_BENCH_HOST=你的域名 AID_BENCH_PORT=443 .venv/bin/python bench.py 你的KEY
```

## 精度与量化

服务默认用 **bf16**（`AID_DTYPE=bf16`）：通过 CPU 的 AMX / AVX512-BF16 单元计算，
与 fp32 相比最大 logit 偏差约 **0.04**，10 条对照样本判决零改变。

**不建议用 int8 动态量化。** 实测在本模型上会造成严重失真：最大 logit 偏移 **10.8**，
10 条样本里 **8 条判决被改变**，会把「AI特征明显」判成「AI特征不明显」。
原因在于分类头只输出单个 logit，量化误差直接落在判决边界上。

回退全精度：

```bash
sed -i 's/^AID_DTYPE=.*/AID_DTYPE=fp32/' .env
```

若机器不支持 BF16，启动时会自动回退 fp32 并打印警告。

## 安全说明

- `.env` 内含密钥的 SHA-256 摘要，已被 `.gitignore` 忽略，**不要提交**
- 服务默认只监听 `127.0.0.1`，要对外提供访问请通过你自己的反向代理
- 校验错误不会回显用户正文；未知路径返回 404，不暴露接口文档
- 生产环境保持 `AID_ENABLE_DOCS=0`，避免暴露 `/docs` 与 `/openapi.json`
- 换 Key 后务必重启服务

## 模型来源与许可

- 模型：[`ronghua/xiaoyu-chinese-ai-detect`](https://huggingface.co/ronghua/xiaoyu-chinese-ai-detect) V3.3
- 底座：中文 RoBERTa（BERT-base，12 层 / 768 hidden / 词表 21128）
- 权重 sha256：`75e56acd525cc7452f70741c898d4ad42dd9304d5ad6df8f45a4726f237d6ea7`
- 模型许可：Apache-2.0（以模型仓库声明为准）
- 本项目代码：Apache-2.0，见 [LICENSE](LICENSE)

模型权重不随仓库提交（单文件 390 MiB 超过 GitHub 单文件 100 MiB 限制）。
两种获取方式任选其一：

**方式一：自动下载（推荐）**

```bash
bash scripts/download-model.sh    # 从 Hugging Face 拉取，并自动校验 sha256
```

**方式二：直接用本仓库 Release 附件**

```bash
mkdir -p model
curl -L -o /tmp/model.tar.gz \
  https://github.com/IKUNHEIHIE/aigc-detect-api/releases/download/v1.0.0/xiaoyu-model-v3.3.tar.gz
tar -xzf /tmp/model.tar.gz -C model
```

附件 `xiaoyu-model-v3.3.tar.gz` 为 362 MiB，包含 `model.safetensors`、`config.json`、
`vocab.txt`、`tokenizer_config.json`、`special_tokens_map.json`。

## 免责声明

检测结果是统计判别，**不能作为创作归属的法律依据**。短文本、译文、人机混写稿的
误判率明显偏高，请结合人工复核后再用于任何有实际后果的场景。
