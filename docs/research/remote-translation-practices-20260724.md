# 远程翻译配置实践调研（2026-07-24）

## 目标

为 VideoSubtitle 的 OpenAI-compatible 翻译配置确定可维护的工程边界。重点不是引入通用 LLM 网关，而是让桌面应用可靠地管理多个翻译 Profile，并安全地处理 Base URL、API Key、Model、连接测试和重试。

## 证据矩阵

| 来源 | 研究快照 | 许可证 | 采用 | 不采用 |
| --- | --- | --- | --- | --- |
| [OpenAI Python SDK](https://github.com/openai/openai-python/tree/8a6adcb3b88d89462a0fc5a81f50d9775c9ca138) | `8a6adcb`，release `v2.48.0` | Apache-2.0 | 每个客户端显式配置 `base_url`、timeout 和有限重试；区分网络、限流、服务端与鉴权错误；解析 `Retry-After` | SDK 默认跟随重定向，不适合直接作为用户自定义 URL 的安全策略；项目当前也无需新增 SDK 依赖 |
| [HTTPX](https://github.com/encode/httpx/tree/b5addb64f0161ff6bfe94c124ef76f6a1fba5254) | `b5addb6`，tag `0.28.1` | BSD-3-Clause | 复用现有依赖；显式 `follow_redirects=False`；分别设置 connect/read/write/pool timeout；通过 `MockTransport` 做离线测试 | `HTTPTransport(retries=...)` 只覆盖连接类错误，不能代替 429/5xx 的应用级策略 |
| [LiteLLM](https://github.com/BerriAI/litellm/tree/7495b1f282268be78b606770b43e9d7e407eff9f) | `7495b1f`，release `v1.93.0` | 主体 MIT，`enterprise/` 另有许可 | 稳定 Profile ID 与 provider 参数分离；真实连接测试；集中秘密脱敏；对 `Retry-After` 建回归测试 | 不引入代理、数据库、虚拟 Key、计费和复杂路由体系 |
| [Open WebUI](https://github.com/open-webui/open-webui/tree/ecd48e2f718220a6400ecf49eafd4867a38feb10) | `ecd48e2`，release `v0.10.2` | Open WebUI License，非标准 SPDX | 多连接、一连接一组 URL/Key/模型；本地 OpenAI-compatible 服务允许无 Key；连接可独立启停 | 不复制其代码或 UI；不开放 catch-all upstream proxy |
| [LibreChat](https://github.com/danny-avila/LibreChat/tree/21dc4a2ef490b86510e4b410fe8f78d52c1d9629) | `21dc4a2`，文档 `v0.8.x` | MIT | Profile 元数据与环境变量 Secret 分层；OpenAI-compatible 与原生 provider 明确分开；启动时快速失败 | 初版不开放任意 headers、参数注入或完整原生 provider 分流 |

补充规范证据：

- [Python `urllib.parse` 安全说明](https://docs.python.org/3/library/urllib.parse.html#url-parsing-security)明确指出 `urlsplit()` 不负责输入校验，调用方必须验证 scheme、host 和各组件。
- [HTTPX 重定向说明](https://www.python-httpx.org/quickstart/#redirection-and-history)说明其默认不跟随重定向；本项目将这一行为显式固定并测试。
- [OWASP SSRF Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html)建议禁用自动重定向，避免绕过初始 URL 校验。
- [RFC 9110 Retry-After](https://www.rfc-editor.org/rfc/rfc9110.html#name-retry-after)规定该字段可以是 HTTP-date 或非负秒数；[RFC 6585 429](https://www.rfc-editor.org/rfc/rfc6585.html#section-4)允许 429 响应给出等待时间。

## 项目现状结论

现有版本已经能编辑 Profile、Base URL、API Key 和 Model，但还不是可交付的远程配置链路：

1. completion 与旧 translation client 各自拼接 `/chat/completions` 并直接调用 `httpx.post`。
2. `/config/llm/.../test` 只返回 `format_only`，没有真实连接。
3. 空字符串、`null` 和掩码都会保留旧 Key，用户无法明确清除凭据。
4. 前端没有主 Profile/fallback 顺序控制；任务创建和 workflow patch 还会强制改回 `deepseek_flash`。
5. DeepSeek 兼容迁移会拒绝非 `deepseek*` 模型，妨碍用户真正自定义。

## 采用结论

- 继续使用多 Profile，而不是退化为单组全局参数。
- 初版只实现 OpenAI Chat Completions 协议；原生 Anthropic、Gemini、Azure 等留给独立 provider adapter。
- Base URL 是 API 根路径。保留用户填写的 `/v1` 等子路径，不静默补删 `/v1`，统一追加 `/chat/completions`。
- 公网地址必须使用 HTTPS。HTTP 仅允许用户显式开启的 loopback/本机服务；无 Key 必须显式选择 `auth_mode=none`。
- 所有请求禁止自动重定向。3xx 作为配置错误返回，避免把授权信息和字幕内容发送到未确认目标。
- Key 更新采用三态协议：省略保留、空或 `null` 清除、非空替换；旧 `********` 只作为兼容的“省略”，永不落盘。
- 不新增系统 Keychain 生产依赖。保留旧版 JSON Key 兼容，并新增 `api_key_env`，使用户可以只持久化环境变量名。Keychain 作为后续独立迁移，不在本次改动中伪装完成。
- 真实连接测试发送固定、无用户数据的最小请求。调用方必须明确确认可能计费；测试不走 fallback、不返回模型正文。
- 网络重试与翻译完整性恢复分开。只重试连接建立失败、429 和少量瞬时 5xx；401/403、其他 4xx、重定向、解析错误和可能已到达 provider 的 read/write timeout 不自动重放。
