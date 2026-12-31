# Free SophNet API 代理 
>  如果觉得该项目有用，欢迎star & fork⭐！

最新更新（2026-12-31）：原 sophnet 匿名 token 方法已失效。已新增 **Sophteam 模式** —— 通过 sophteam 内置消息接口驱动账号下的 agent，以 OpenAI 兼容接口使用只能在 sophteam 内部消费的额度（拉新/活动额度）。详见下文 [Sophteam 模式（新）](#sophteam-模式新)。

> **声明：**  
> 仅供网络安全学习交流使用
> 请在24小时内删除，造成的任何后果与项目开发者无关

这是一个轻量级的 API 代理服务，专注于转发请求到 SophNet API 服务。支持流式响应输出，API 密钥映射，自动获取匿名 token，以及 IP 访问控制。

## 功能特点

- 兼容 OpenAI `/v1/chat/completions` 接口格式
- 支持流式输出 (SSE)
- 支持自动获取 SophNet 匿名 token
- 支持自定义转发目标路径
- 支持请求字段别名映射（如 model 到 model_id）
- 支持 OpenAI Function Calling 与 Tools 功能
- API 密钥映射，便于管理和保护实际 API 密钥
- IP 白名单/黑名单访问控制
- 可配置的请求和响应日志记录
- 支持 HTTP 代理
- 健康检查
- 支持获取模型列表
- **Sophteam 模式（新）**：复用已登录的 sophteam 会话，在 sophteam 内部完成对话，支持 13 个模型与 SSE 流式输出

## Sophteam 模式（新）

### 为什么需要它

sophteam（`https://sophteam.sophnet.com`，登录后即截图中的团队协作界面）调整了额度规则：通过拉新/活动获得的额度**只能用于 sophteam 内部**，不能再通过 sophnet API 使用。
本模式把 sophteam 内置的「消息 → agent 回复」链路包装成 OpenAI 的 `/v1/chat/completions`，从而让这些额度继续以标准 API 的方式被使用。

### 工作方式

1. 代理使用你在 `config.yml` 中填写的 sophteam 登录会话（`token` / `refresh_token`）。
2. 读取 `GET /api/digital-employee/models` 获取可用模型（数量与名称以平台实时返回为准，如巅峰/卓越/专业/高效档位、Qwen4-Max-Preview、Qwen3.8-Max、DeepSeek-V4-Pro、Kimi-K3.1-Pro 等）。
3. 自动查找一个名为 `API Proxy` 的专用 agent；找不到时会自动创建一个（只创建一次，之后复用）。
4. 每次请求：切换该 agent 到请求的模型 → 把 OpenAI 的 `messages` 打包成一条消息发到它的私聊 → 通过实时事件（WebSocket）等待该 agent 的回复 → 包装成 OpenAI 的响应返回。
5. `stream: true` 时输出标准 OpenAI SSE（`chat.completion.chunk` + `data: [DONE]`）。

> **频道模型（可选）**：`/v1/models` 里还会列出你账号下「与单个 agent 的私聊频道」，id 是频道 id（`ch_...`，`owned_by` 为 `sophteam-channel`）。
> 请求时把 `model` 填成频道 id，代理会直接和该私聊里的 agent 对话（用 agent 自己的模型与人格，**不切换模型**），等价于网页上在该私聊中发消息。

### 快速配置

1. 在浏览器登录 `https://sophteam.sophnet.com`，打开 DevTools → Console，取出会话：

   ```js
   JSON.parse(localStorage.getItem('sophteam.sophnet.session.v1'))
   // → { token: "eyJhbGciOi...", refreshToken: "..." }
   ```

2. 复制示例配置并填入会话，开启 sophteam：

   ```bash
   cp config.yml.example config.yml
   ```

   ```yaml
   workers: 1            # 建议单 worker：专用 agent 的请求在进程内串行
   sophteam:
     enabled: true
     token: "eyJhbGciOi..."        # 上面取到的 token
     refresh_token: "..."           # 可选，用于自动刷新 token
     server_id: "srv_sophteam"      # 个人空间（默认）
     org_id: "srv_sophteam"
     agent_id: ""                   # 可选；留空自动查找/创建名为 API Proxy 的 agent
     model_aliases: {}              # 可选：{"gpt-4o": "Qwen4-Max"}
   ```

3. 启动服务（与原来一致）：

   ```bash
   uv sync
   uv run soph_forward        # 或 docker compose up -d
   ```

### 请求示例

```bash
# 查看模型列表（返回的 id 为模型显示名，如 Qwen4-Max-Preview、DeepSeek-V4-Pro；填 sophteam_model_id 也可以）
curl http://localhost:8000/v1/models

# 也可以直接和频道里的 agent 对话（model = ch_...）
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "ch_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "messages": [{"role": "user", "content": "你好"}]}'

# 非流式
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-2jc7k79eca#" \
  -d '{
    "model": "Qwen4-Max",
    "messages": [
      {"role": "system", "content": "你是一个简洁的助手。"},
      {"role": "user", "content": "用一句话介绍杭州西湖。"}
    ]
  }'

# 流式
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-2jc7k79eca#" \
  -d '{"model": "DeepSeek-V4-Pro", "stream": true, "messages": [{"role": "user", "content": "你好"}]}'
```

### 行为与限制

- **对话上下文**：OpenAI `messages` 中的 `system` 指令、历史对话会被打包进同一条 sophteam 消息，因此多轮请求是无状态的（服务端不保存上下文），与原模式一致。
- **模型切换**：通过 `PATCH .../agents/{agent_id}/profile` 切换专用 agent 的模型。不同模型共享同一个 agent，所以**同一时间只处理一个请求**（进程内排队）。如需并行可配置多个 worker 进程（每个进程有独立锁，但会共用同一 agent）。
- **模型名变化**：sophteam 的模型显示名会随平台调整（例如 `Qwen4-Max` → `Qwen4-Max-Preview`）。除精确匹配（id / 显示名 / `sophteam/` 前缀）外，还支持唯一的宽松前缀匹配；也可以在 `model_aliases` 里写死映射。
- **流式是模拟的**：sophteam 上游是一次性返回完整回复，代理拿到完整文本后按 `stream_chunk_size` 切块推送，因此首 token 延迟 = 完整回复耗时，但客户端兼容 OpenAI SSE。
- **不支持**：图片输入（会忽略并提示）、OpenAI Function Calling / `tools`（会被忽略，模型只输出文本）、`temperature`/`top_p`/`stop`/`max_tokens` 等采样参数（sophteam 上游不接受）。
- **token 刷新**：配置了 `refresh_token` 时，access token 过期前会自动调用 `POST /api/sys/login/refresh` 刷新（内存中更新，不写回 config.yml）。若刷新失败请重新从浏览器获取会话。
- **专用 agent**：首次启用会自动创建一个名为 `API Proxy` 的 agent。它只用于代理，不建议在 sophteam 网页里删除或改它的模型；也可以在 `agent_id` 指定其它 agent。
- **排障**：若上游返回 `model_request_invalid`（`The model rejected this request`），说明 sophteam 的模型网关拒绝了该次 run，通常是账号额度/试用次数用尽或模型暂时不可用；请到 sophteam 页面确认余额与模型状态（代理会把上游的 error code/message 原样放在 OpenAI 风格错误里）。

## 快速开始
### 小白向快速启动脚本
（linux需要先安装docker compose，windows需要先安装docker desktop）
```
git clone https://github.com/Anionex/free-sophnet-api
cd free-sophnet-api
cp config.yml.example config.yml
docker compose up -d
# 请求默认密匙为“sk-2jc7k79eca#”
```
### 从源码开始启动（进阶向）
```
git clone https://github.com/Anionex/free-sophnet-api
cd free-sophnet-api
```
1. 复制示例配置文件并根据需要修改：

   ```
   cp config.yml.example config.yml
   ```

2. 编辑 `config.yml` 文件，设置你的配置参数(也可以直接全部保持默认)。

### 依赖库

使用项目的 pyproject.toml 安装:<br>
使用pip来安装：
```
pip install -e .
```

✨或者使用 `uv`（推荐）:

```
uv sync # 环境安装
uv run soph_forward # 运行
```

### 启动服务

由于 uvloop 依赖不支持 windows, 故推荐在 linux 上启动:

```
python -m src.main
```

服务默认在 `0.0.0.0:8000` 上启动，可以通过修改代码中的端口号来更改。

### 启动服务(docker, ✨推荐)

(可选步骤):
1. 在 `docker-compose.yml` 中添加 `restart: always` 以开机自启动.
2. 编辑 `ports` 端口映射 (服务在容器内监听 `8000` 端口).

启动:

```
docker compose up -d
```

## 使用方法

服务启动后，可以将原本发送到 OpenAI API 的请求改为发送到：

```
http://localhost:8000/v1/chat/completions
```

在请求头中使用你在配置文件中设置的前端密钥（默认为sk-2jc7k79eca#）：

```
Authorization: Bearer your_frontend_key
```

服务会自动将其映射为实际的 SophNet API 密钥或自动获取匿名 token。

### 自定义转发路径

你可以在配置文件中设置 `forward_chat_path` 参数来自定义转发目标的路径。例如：

```yaml
# 将请求转发到 SophNet 特定路径
forward_chat_path: "/api/open-apis/projects/Ar79PWUQUAhjJOja2orHs/chat/completions"
```

### 字段别名映射

你可以在配置文件中设置 `field_aliases` 参数来自定义请求JSON数据中字段名的转换规则：

```yaml
field_aliases:
  "model": "model_id"  # 将请求中的model字段转换为model_id
```

使用此配置，当发送以下请求时：

```json
{
  "model": "DeepSeek-V3-Fast",
  "messages": [
    {
      "role": "user",
      "content": "你好"
    }
  ],
  "temperature": 0,
  "stream": true
}
```

服务会自动将其转换为以下格式后再转发：

```json
{
  "model_id": "DeepSeek-V3-Fast",
  "messages": [
    {
      "role": "user",
      "content": "你好"
    }
  ],
  "temperature": 0,
  "stream": true
}
```

字段别名功能会递归应用到嵌套的对象和数组中，非常适合处理复杂的JSON结构。

### 请求示例

使用 curl 发送请求：

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your_frontend_key" \
  -d '{
    "model": "DeepSeek-V3-Fast",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": true
  }'
```

```powershell
# powershell
curl -X POST http://localhost:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -H "Authorization: Bearer your_frontend_key" `
  -d '{
    "model": "DeepSeek-V3-Fast",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": true
  }'
```

## 健康检查

可以通过访问 `/health` 端点来检查服务是否正常运行：

```
http://localhost:8000/health
```

## 获取模型列表

可以通过访问 `/v1/models` 端点查询可用的模型：

```
http://localhost:8000/v1/models
```

## 如何获得更好的性能？

研究发现性能瓶颈在于官网对/chat/completions接口的rate limit。因此解决方案是使用代理池发出请求以尽量减少被限制的次数。

在config.yml中配置代理：

```
# 代理服务器URL(如果需要)
# 示例: socks5://127.0.0.1:7890 推荐使用socks5
```

同时，在config.yml中设置参数：

```
keepalive_timeout: 0
force_close: true
```

当配置了proxy，脚本会自动将请求头中的 `x-real-ip` 等字段统一设置为当前发起请求的IP地址。虽然实测没有太多差别；

压测命令(evalscope)：

```bash
uv run tests/bench.py --host http://localhost:8000
# 或
python tests/bench.py --host http://localhost:8000
```

> [!NOTE]
> 需要主程序正在运行, 上面的 `--host` 参数设置为主程序绑定的地址.

压测结果:

| 项目                       | 优化前    | 优化后    |
| :------------------------- | :-------- | :-------- |
| 并发数                     | 16        | 16        |
| 总请求数                   | 100       | 100       |
| 成功请求数                 | 42        | 88        |
| 失败请求数                 | 58        | 12        |
| 输出吞吐量 (tok/s)         | 797.8415  | 951.4029  |
| 总吞吐量 (tok/s)           | 827.2852  | 992.081   |
| 请求吞吐量 (req/s)         | 1.4652    | 1.8644    |
| 平均延迟 (s)               | 7.3841    | 7.6495    |
| 平均首次 token 时间 (s)    | 0.8123    |           |
| 平均每个输出 token 时间 (s) | 0.0122    |           |
| 测试总耗时 (s)             |           | 47.1998   |

优化后详细测试结果:

| Percentiles | TTFT (s) | ITL (s) | TPOT (s) | Latency (s) | Input tokens | Output tokens | Output (tok/s) | Total (tok/s) |
| :---------- | :------- | :------ | :------- | :---------- | :------------ | :------------ | :------------- | :------------ |
| 10%         | 0.4447   | 0.0108  | 0.015    | 3.956       | 13            | 237           | 44.2754        | 48.2932       |
| 25%         | 0.4718   | 0.0293  | 0.0154   | 7.0817      | 17            | 361           | 48.9376        | 51.8933       |
| 50%         | 0.5084   | 0.0342  | 0.0174   | 8.8157      | 23            | 450           | 53.9693        | 57.393        |
| 66%         | 0.528    | 0.0363  | 0.0183   | 9.545       | 26            | 526           | 58.0365        | 61.0627       |
| 75%         | 0.5557   | 0.0391  | 0.019    | 10.0414     | 27            | 567           | 59.1532        | 62.4369       |
| 80%         | 0.5686   | 0.0435  | 0.0194   | 10.2598     | 31            | 582           | 61.1363        | 63.1524       |
| 90%         | 0.7113   | 0.0637  | 0.0205   | 10.8933     | 33            | 617           | 62.8718        | 66.3666       |
| 95%         | 0.7288   | 0.0779  | 0.0216   | 11.759      | 35            | 670           | 65.0002        | 67.1137       |
| 98%         | 0.957    | 0.1292  | 0.0225   | 13.7054     | 37            | 762           | 68.2566        | 73.3314       |
| 99%         | 0.957    | 0.1763  | 0.0225   | 13.7054     | 37            | 762           | 68.2566        | 73.3314       |

本人水平有限，仅作参考 如果有更好的方法，欢迎交流！
