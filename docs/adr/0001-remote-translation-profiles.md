# ADR 0001：远程翻译 Profile 与受控传输

- 状态：Accepted
- 日期：2026-07-24
- 适用版本：0.1.4+

## 背景

0.1.3 已有 `llm.profiles` 和前端 Profile 编辑器，但运行时仍强制使用 DeepSeek，远程请求分散在多个 client 中，连接测试也是占位实现。用户需要自定义 Base URL、API Key 和 Model，并要求参考成熟开源实践后进行工程化重构。

## 决策

### Profile

保留稳定 ID 的多 Profile 模型。OpenAI-compatible Profile 的公共字段为：

- `provider` / `api`
- `display_name`（稳定 ID 与用户可编辑名称分离）
- `model_name`（仅供界面展示；旧配置缺失时展示层回退到 `model_id`）
- `model_id`（唯一发送给 provider 的模型值）
- `base_url`
- `auth_mode`: `bearer` 或 `none`
- `api_key_env`
- `allow_insecure_http`
- `timeout`
- `request_retries`
- 既有 thinking、reasoning 和 prompt 参数

`api_key` 仍可作为 0.1.x 兼容持久字段，但不属于公共响应。运行时优先解析 `api_key_env`，否则使用兼容配置值。

### Secret 协议

公共响应只返回 `api_key_configured` 与 `credential_source`，不返回真实 Key 或掩码。专用服务接口使用显式的 `credential_action`：

- `keep`：只允许已有服务，复用已保存凭据；
- `replace`：携带非空 `api_key`，或在 Profile 中提供新的 `api_key_env` 引用；两者都没有时拒绝；
- `clear`：显式清除凭据。

旧的全量配置接口继续兼容“省略即保留、空值即清除、`********` 即保留”，但新界面不再依赖这种隐式语义。

导出与错误响应不得包含真实 Key。系统 Keychain 需要新增生产依赖、迁移事务与 Windows 打包验证，因此本 ADR 不授权引入；`api_key_env` 是本阶段无新增依赖的安全存储路径。

### URL 与认证

Base URL 必须通过结构化校验：只允许 HTTP(S)、host 必填，禁止 userinfo、query、fragment、反斜杠和控制字符。公网只允许 HTTPS；HTTP 只允许显式开启的本机目标。

客户端保留 Base URL 子路径并追加 `chat/completions`，不猜测 `/v1`。完整的 `.../chat/completions` 不是 Base URL，保存时拒绝。`auth_mode=none` 不发送 `Authorization`；`bearer` 仅在解析到非空 Key 后发送。

### 请求、重试和测试

completion 与 translation client 共用一个 `httpx` 传输层，并显式禁用重定向。

- 可重试：ConnectError、ConnectTimeout、429、500、502、503、504。
- 不重试：3xx、401、403、其他 4xx、read/write timeout、响应 JSON/结构错误。
- `Retry-After` 支持秒数和 HTTP-date，等待上限 60 秒。
- 网络重试由 Profile 的 `request_retries` 控制；翻译完整性重试继续使用独立预算。

连接测试可使用未保存草稿，或通过服务 ID 复用已保存凭据；它发送固定短文本且不走 fallback。未设置 `acknowledge_cost=true` 时只做本地校验；明确确认后才发送真实请求。探针禁用自动重试和重定向，并限制响应体大小。响应只包含结果、阶段、延迟、provider/model 和安全错误摘要，不返回 completion 内容。

常规设置与翻译服务使用不同写入域。常规设置接口采用白名单更新，不能修改服务集合、主要服务或备用链；服务 CRUD 只返回脱敏的服务状态，由界面局部合并，因此任一侧未保存的草稿不会被另一侧覆盖。服务集合和翻译链在同一原子更新中校验，禁止重复、未知或不支持的链路引用。

### 任务选路

工作流只决定 basic/advanced 的处理策略和 thinking 等请求参数，不覆盖用户选择的 provider chain。任务优先使用显式请求的 `translation_profile`/`fallback_chain`，否则使用配置中的主 Profile 和 fallback，并把有效链冻结到任务快照中。

当前统一 JSON 管线只接受可构造 OpenAI-compatible completion client 的 Profile。未知、重复或 `local_ct2` Profile 在全量配置、专用链路接口和单任务覆盖三个入口均提前拒绝，不能保存后再由运行时静默跳过。

## 兼容与迁移

- 增加 `config_version: 2`，旧配置加载时补齐新字段，不删除已有 Key。
- v1/v2 配置加载后执行与写入接口相同的 URL 和链路校验；非法远程 URL 启动时 fail-closed，不能进入公共配置响应。
- 配置更新先完成校验和临时文件原子替换，成功后才交换进程内存状态；写盘失败时内存和磁盘都保持原值。
- 保留固定 `deepseek_flash` 默认 Profile，但不再强迫其模型名以 `deepseek` 开头。
- 旧掩码回传继续按“保留”解释；新响应不再生成掩码。
- 旧任务请求不传 Profile 时使用当前配置链，因此默认安装行为仍为 DeepSeek。

## 后果

收益是用户配置真正进入运行链路，两个 OpenAI-compatible 客户端共享同一安全策略，并可通过离线 MockTransport 完整验证。代价是配置和 UI 增加了少量显式项；未选择 Keychain 时，直接输入的兼容 Key 仍会写入本地配置文件，因此文档和 UI 必须把环境变量方案作为更安全选项，不能宣称已实现加密存储。
