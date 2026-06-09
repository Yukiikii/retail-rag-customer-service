# 电商智能客服系统 — 项目全貌

> 一个基于 RAG（检索增强生成）架构的电商智能客服系统，具备多轮对话记忆能力。
> 可在简历上写成「独立开发的全链路 AI 应用项目」。

---

## 目录

- [1. 项目概览](#1-项目概览)
- [2. 目录结构](#2-目录结构)
- [3. 系统架构](#3-系统架构)
- [4. 数据流详解](#4-数据流详解)
- [5. 核心模块](#5-核心模块)
- [6. 关键代码解读](#6-关键代码解读)
- [7. 技术踩坑记录](#7-技术踩坑记录)
- [8. 关键技术决策](#8-关键技术决策)
- [9. 运行方式](#9-运行方式)
- [10. API 文档](#10-api-文档)
- [11. 依赖清单](#11-依赖清单)
- [12. 演进路线](#12-演进路线)
- [13. 面试追问与回答](#13-面试追问与回答)

---

## 1. 项目概览

| 维度 | 选型 |
|---|---|
| 项目类型 | 单机 DEMO，可平滑演进到生产环境 |
| 核心范式 | RAG（Retrieval-Augmented Generation） |
| 前端 | 纯 HTML/CSS/JS（单文件，~270 行） |
| 后端 | Python FastAPI + uvicorn（~95 行） |
| 知识库 | 15 条中文电商 FAQ，纯文本文件 |
| 向量化 | 阿里云百炼 DashScope `text-embedding-v2`（1536 维） |
| 向量存储 | ChromaDB（本地持久化，SQLite） |
| 对话生成 | DeepSeek `deepseek-chat`（兼容 OpenAI SDK） |
| 多轮记忆 | 无状态后端 + 前端维护 `chatHistory[]` 数组 |
| 跨域 | FastAPI CORSMiddleware，全开 |

**一句话描述**：用户通过微信风格聊天界面提问 → 后端从 FAQ 知识库中语义检索相关上下文 → 交由 DeepSeek 大模型结合对话历史生成温暖自然的客服回复。

---

## 2. 目录结构

```
deepseek-customer-service/
├── faq.txt               # 📚 FAQ 知识库源文件（15 条问答对）
├── db_setup.py            # 🔧 向量化入库脚本（一次性运行）
├── chroma_db/             # 💾 ChromaDB 持久化目录（自动生成）
│   ├── chroma.sqlite3     #     向量元数据（SQLite）
│   └── <uuid>/            #     向量索引文件
├── main.py                # 🚀 FastAPI 后端服务
├── index.html             # 🎨 微信风格聊天前端
├── ARCHITECTURE.md        # 📖 架构文档
├── PROJECT.md             # 📋 本文档（项目全貌 + 简历指南）
├── venv/                  # 🐍 Python 虚拟环境
└── .claude/               # Claude Code 配置（IDE 辅助）
```

---

## 3. 系统架构

```
┌──────────────┐     POST /api/chat      ┌──────────────────┐     ┌───────────────┐
│              │ ────────────────────────▶│                  │────▶│  AliCloud     │
│  index.html  │   { messages: [...] }   │    main.py       │     │  DashScope    │
│  (浏览器)     │                         │   (FastAPI)      │     │  Embedding    │
│              │◀──────────────────────── │                  │◀────│  (1536维)     │
└──────────────┘   { answer, sources }   └──────────────────┘     └───────────────┘
                                                    │
                                                    │ similarity_search(top-2)
                                                    ▼
                                           ┌──────────────────┐
                                           │   chroma_db/     │
                                           │   (ChromaDB)     │
                                           └──────────────────┘
                                                    │
                                                    │ FAQ 上下文
                                                    ▼
                                           ┌──────────────────┐
                                           │   DeepSeek API   │
                                           │  deepseek-chat    │
                                           └──────────────────┘
```

**两层 API 调用**：

| 调用 | 服务 | 模型 | 时机 | 用途 |
|---|---|---|---|---|
| 第 1 层 | 阿里云百炼 DashScope | `text-embedding-v2` | 每次请求 | 将用户问题编码为 1536 维向量 → ChromaDB 检索 |
| 第 2 层 | DeepSeek | `deepseek-chat` | 每次请求 | 接收 FAQ 上下文 + 对话历史 → 生成客服回复 |

---

## 4. 数据流详解

### 4.1 一次完整的对话请求

```
用户输入: "快递找不到了怎么办？"
         │
         ▼
┌─ index.html ───────────────────────────────────────────────────┐
│ 1. chatHistory.push({role:"user", content:"快递找不到了..."})   │
│ 2. fetch POST /api/chat  →  { messages: chatHistory }          │
└────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─ main.py ──────────────────────────────────────────────────────┐
│ 3. latest_query = history[-1].content   # 取最后一条用户消息    │
│ 4. docs = vectordb.similarity_search(latest_query, k=2)        │
│    → DashScope text-embedding-v2 编码查询                      │
│    → ChromaDB 余弦相似度检索 top-2 FAQ                          │
│ 5. deepseek_messages = [                                        │
│      {role:"system", content: SYSTEM_TEMPLATE + FAQ上下文},     │
│      ...全部 chatHistory (user + assistant 角色完整保留)        │
│    ]                                                            │
│ 6. DeepSeek deepseek-chat 生成回复                              │
│ 7. return { answer: "...", sources: ["FAQ问题1", "FAQ问题2"] }  │
└────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─ index.html ───────────────────────────────────────────────────┐
│ 8. addBubble('assistant', data.answer)   # 渲染 AI 气泡        │
│ 9. chatHistory.push({role:"assistant", content: data.answer})   │
│    → 完成记忆闭环，下一轮对话带上全部历史                        │
└────────────────────────────────────────────────────────────────┘
```

### 4.2 多轮对话记忆机制

采用**无状态 RESTful 架构**：后端不存会话，前端维护 `chatHistory[]` 数组，每次请求将完整历史发送。

```
第 1 轮:
  chatHistory = [{role:"user", content:"你们有退货运费险吗？"}]
  → DeepSeek: "亲，我们暂时没有运费险哦。但质量问题退货运费由我们承担～"

  chatHistory.push({role:"assistant", content:"亲，我们暂时没有..."})

第 2 轮:
  chatHistory = [
    {role:"user",      content:"你们有退货运费险吗？"},
    {role:"assistant", content:"亲，我们暂时没有运费险哦..."},
    {role:"user",      content:"那怎么申请退货？"}   ← "那" 指代上文的退货
  ]
  → DeepSeek 理解上下文，回复「在订单详情页点击申请售后...」✅
```

**为什么放前端不放后端**：

| 方案 | 优点 | 缺点 |
|---|---|---|
| 前端维护（当前） | 后端无状态，易扩展；前端天然持上下文 | 刷新页面丢历史 |
| Redis 集中存储 | 支持断线重连、多端同步 | 增加基础设施复杂度 |
| 后端内存 | 实现简单 | 不持久、不可扩展 |

当前 DEMO 选前端方案，是因为职责清晰、零额外依赖。生产环境建议改用 Redis。

---

## 5. 核心模块

### 5.1 `faq.txt` — 知识库源文件

- **格式**：`Q:` / `A:` 问答对，空行分隔
- **数量**：15 条
- **覆盖领域**：

| 类别 | 条数 | 内容 |
|---|---|---|
| 退换货 | 6 | 申请流程、退款时效、运费承担、超期处理、破损处理、描述不符 |
| 发票 | 2 | 电子发票开具、公司抬头 / 信息修改 |
| 发货与物流 | 4 | 发货时效、物流查询、虚假签收、物流停滞 |
| 订单与支付 | 2 | 地址修改、支付状态异常 |
| 人工客服 | 1 | 转人工方式、服务时间 |

### 5.2 `db_setup.py` — 向量化入库脚本（离线运行）

```
流程: faq.txt → 按空行切分 → 提取 Q: 行作为元数据
                → DashScope text-embedding-v2 编码
                → ChromaDB 持久化到 ./chroma_db/
```

| 步骤 | 关键代码 | 说明 |
|---|---|---|
| 读取 FAQ | `open("faq.txt").read().split("\n\n")` | 按空行切分 15 个问答对 |
| 构建 Document | `Document(page_content=..., metadata={...})` | LangChain 标准数据结构 |
| 向量化存储 | `Chroma.from_documents(documents, embeddings, persist_directory)` | DashScope 云端编码 → 1536 维向量 |

### 5.3 `main.py` — FastAPI 后端服务

| 组件 | 技术 | 所属行号 |
|---|---|---|
| Web 框架 | FastAPI | 15-17 |
| CORS 中间件 | CORSMiddleware（全开） | 20-26 |
| Embedding 客户端 | DashScopeEmbeddings | 29-32 |
| 向量库 | Chroma（LangChain 封装） | 35 |
| LLM 客户端 | OpenAI SDK → DeepSeek | 38 |
| 请求模型 | Pydantic `Message` / `ChatRequest` | 41-46 |
| System Prompt | 模板化，动态注入 FAQ 上下文 | 49-60 |
| 核心路由 | `POST /api/chat` | 62-90 |

### 5.4 `index.html` — 聊天前端

| 层级 | 实现 |
|---|---|
| **视觉** | 微信绿 (#07C160) 顶栏、气泡尖角 CSS 伪元素、对话背景纹理 |
| **消息渲染** | 用户右侧绿泡 👤、AI 左侧白泡 🤖、入场动画 |
| **加载态** | 三点跳动 typing dots |
| **输入** | Enter 发送、Shift+Enter 换行、自适应高度 |
| **多轮记忆** | `chatHistory[]` 全局数组，闭环读写 |
| **错误处理** | 网络异常 + HTTP 错误 均有友好提示 |
| **响应式** | 手机框 430px、滚动条美化 |

---

## 6. 关键代码解读

### 6.1 后端核心路由 (`main.py` L62-90)

```python
@app.post("/api/chat")
async def chat(req: ChatRequest):
    history = req.messages

    # ① 取用户最后一条消息去检索
    latest_query = history[-1].content
    docs = vectordb.similarity_search(latest_query, k=2)
    context = "\n\n".join(d.page_content for d in docs)

    # ② 构建消息列表：system(FAQ上下文) + 完整对话历史
    deepseek_messages = [
        {"role": "system", "content": SYSTEM_TEMPLATE.format(context=context)}
    ]
    for msg in history:
        deepseek_messages.append({"role": msg.role, "content": msg.content})

    # ③ 调用 DeepSeek
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=deepseek_messages,
        temperature=0.7,
        max_tokens=1024,
    )

    # ④ 返回答案 + 参考来源
    return {
        "answer": resp.choices[0].message.content,
        "sources": [d.metadata.get("question", "") for d in docs],
    }
```

**设计要点**：

- FAQ 上下文放在 System Prompt 里，而非拼在用户消息中 — 这样模型把它当作「背景知识」而非「用户说的话」
- 对话历史原样保留 `role` 信息 — `user` 和 `assistant` 的角色标记让模型理解对话结构
- `k=2` 取 top-2 检索结果 — 15 条 FAQ 中取 2 条覆盖面足够，多了反而噪音

### 6.2 前端多轮记忆 (`index.html` L175-256)

```javascript
// 全局对话历史 — 多轮记忆的核心
let chatHistory = [];

async function send() {
    const q = input.value.trim();
    // ...

    // ① 用户消息入队
    chatHistory.push({ role: "user", content: q });

    // ② 完整历史发送给后端
    const res = await fetch(API, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages: chatHistory })
    });

    const data = await res.json();

    // ③ AI 回复也入队，完成记忆闭环
    chatHistory.push({ role: "assistant", content: data.answer });
}
```

**为什么是数组而非字符串**：

```javascript
// ❌ 错误做法：拼成一个大字符串
body: JSON.stringify({ question: "之前聊了A，现在问B" })
// → 模型无法区分谁说了什么，容易混淆上下文

// ✅ 正确做法：保留 role 标记的对话结构
body: JSON.stringify({ messages: [
    { role: "user", content: "A" },
    { role: "assistant", content: "回复A" },
    { role: "user", content: "B" }
]})
// → 模型清楚知道每句话是谁说的，理解对话脉络
```

---

## 7. 技术踩坑记录

### 坑 1：本地 Embedding 模型的网络依赖

**现象**：`from sentence_transformers import SentenceTransformer` 执行时卡死，进程无响应。

**根因**：`sentence_transformers` 在 `import` 时触发 `huggingface_hub` 的网络检查，国内网络环境下 Hugging Face API 不可达导致进程阻塞。即使 `local_files_only=True` 也无法解决导入阶段的网络调用。

**解决**：放弃本地 Embedding，全面切换到阿里云百炼 DashScope Embedding API（`text-embedding-v2`）。

**经验**：本地模型 ≠ 离线可用。`sentence-transformers` 的导入链会经过 `transformers → huggingface_hub → httpx → click`，每个环节都可能触发网络请求。在受网络限制的环境中，云端 API 反而更可靠。

### 坑 2：`.pyc` 缓存损坏导致进程崩溃

**现象**：中断进程后，后续所有 Python 命令都报 `OSError: [Errno 89] Operation canceled`。

**根因**：`kill` 信号发送时 Python 正在编译 `click/termui.py` 为 `.pyc`，文件被截断损坏。之后每次 `import click` 读这个损坏文件就报错。

**排查过程**：
1. 先怀疑网络问题 → 加 `HF_HUB_OFFLINE=1` 无效
2. 用 `python -u -c "print('start'); import ..."` 二分定位卡在哪里 → 卡在 `import click`
3. 看完整 traceback → `get_data` 读到损坏的 `.pyc`

**解决**：删除所有 `__pycache__`，或 `pip install --force-reinstall` 重建。

**经验**：永远用 `Ctrl+C` 而非 `kill -9` 终止 Python 进程。遇到莫名其妙的 `Operation canceled` 错误先清 `__pycache__`。

### 坑 3：Embedding 维度不匹配

**现象**：`chromadb.errors.InvalidArgumentError: Collection expecting embedding with dimension of 384, got 1536`

**根因**：旧的 `chroma_db` 里存的是 `all-MiniLM-L6-v2` 的 384 维向量，新的 DashScope 输出 1536 维。ChromaDB 的 collection 创建后维度固定，不能追加不同维度的数据。

**解决**：`rm -rf chroma_db` 删掉旧库，用新 Embedding 重建。

**经验**：向量数据库的 collection schema（尤其是维度）是创建时锁定的。切换 Embedding 模型时必须重建整个库。

### 坑 4：Pip 包元数据损坏

**现象**：`pip install` 报 `Invalid version: '2.20.0 2'`，无法安装任何包。

**根因**：`--force-reinstall` 中断后，pip 的包元数据处于半卸载状态（已 uninstall 旧版本但没 install 新版本），版本号字段变成了 corrupt 字符串。

**解决**：`rm -rf venv && python3 -m venv venv` 彻底重建虚拟环境。

**经验**：虚拟环境是最轻量的隔离单元，坏了就删。不要在损坏的 venv 上修修补补。

---

## 8. 关键技术决策

| 决策 | 最终选择 | 放弃的选项 | 原因 |
|---|---|---|---|
| Embedding 方案 | 阿里云 DashScope API | 本地 `sentence-transformers` | 网络问题、缓存损坏、macOS 兼容性，云端 API 零环境依赖 |
| 向量存储 | ChromaDB（SQLite） | FAISS / Pinecone | 轻量零配置，SQLite 单文件持久化，无需额外服务 |
| LLM 调用 | OpenAI 兼容 SDK → DeepSeek | 原生 HTTP 请求 | DeepSeek 官方提供 OpenAI 兼容端点，SDK 内置重试和错误处理 |
| 多轮记忆 | 前端维护 `chatHistory[]` | 后端 Session / Redis | DEMO 阶段职责清晰，前端天然持上下文，后端无状态易扩展 |
| 前端架构 | 纯 HTML/CSS/JS | React/Vue 框架 | 零构建步骤，浏览器直接打开，适合快速验证 |
| API Key 管理 | 代码顶部明文 | 环境变量 / .env | DEMO 便捷优先；文档已注明生产环境迁移方案 |

---

## 9. 运行方式

### 环境要求

- Python 3.10+
- macOS / Linux / Windows
- 可访问阿里云 DashScope API 和 DeepSeek API

### 启动步骤

```bash
# 1. 进入项目目录
cd deepseek-customer-service

# 2. 创建并激活虚拟环境
python3 -m venv venv
source venv/bin/activate

# 3. 安装依赖
pip install dashscope langchain-community chromadb openai uvicorn fastapi

# 4. 构建 FAQ 向量库（首次运行 / FAQ 内容变更后）
python db_setup.py
# 输出: ✅ 成功将 15 条问答对写入向量数据库

# 5. 启动后端服务
python main.py
# 输出: Uvicorn running on http://0.0.0.0:8000

# 6. 打开前端
open index.html
# 或在浏览器直接打开 index.html
```

### 验证

```bash
# 终端测试
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"快递找不到了怎么办？"}]}'
```

---

## 10. API 文档

### `POST /api/chat`

**请求**：

```json
{
  "messages": [
    {"role": "user", "content": "有运费险吗？"},
    {"role": "assistant", "content": "亲，暂时没有哦。但质量问题的退货运费由我们承担～"},
    {"role": "user", "content": "那怎么申请退货？"}
  ]
}
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `messages` | `List[{role, content}]` | 是 | 完整对话历史，按时间顺序排列 |
| `messages[].role` | `string` | 是 | `"user"` 或 `"assistant"` |
| `messages[].content` | `string` | 是 | 消息正文 |

**响应**：

```json
{
  "answer": "亲，您可以在订单详情页点击\"申请售后\"，选择\"退货退款\"或\"换货\"，填写原因后提交就可以啦！审核通过后我们会在1-3个工作日内安排上门取件哦～ 🌸",
  "sources": [
    "我购买的商品不满意，如何申请退换货？",
    "退换货运费由谁承担？"
  ]
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `answer` | `string` | DeepSeek 生成的客服回复 |
| `sources` | `List[string]` | 检索到的 FAQ 问题（用于溯源/调试） |

### Swagger UI

服务启动后访问 `http://localhost:8000/docs` 可查看交互式 API 文档。

---

## 11. 依赖清单

| 包名 | 版本 | 用途 |
|---|---|---|
| `fastapi` | 0.136+ | Web 框架 |
| `uvicorn` | 0.49+ | ASGI 服务器 |
| `openai` | 2.41+ | DeepSeek API 客户端（OpenAI 兼容） |
| `dashscope` | 1.25+ | 阿里云百炼 SDK |
| `langchain-community` | 0.4+ | DashScopeEmbeddings + Chroma 封装 |
| `langchain-core` | 1.4+ | Document 数据结构 |
| `chromadb` | 1.5+ | 向量数据库 |
| `pydantic` | 2.13+ | 请求/响应数据校验 |

完整安装命令：
```bash
pip install dashscope langchain-community chromadb openai uvicorn fastapi
```

---

## 12. 演进路线

| 阶段 | 改动 | 说明 |
|---|---|---|
| **当前 DEMO** | — | 单机运行，本地 ChromaDB，双云端 API |
| **生产 V1** | 环境变量 + Docker | API Key 移入 `.env`，容器化部署 |
| **生产 V2** | 会话管理 | Redis 存储 `chatHistory`，支持刷新不丢上下文 |
| **生产 V3** | FAQ 管理后台 | 可视化增删改 FAQ，变更后自动重建向量库 |
| **生产 V4** | 混合检索 | BM25 关键词 + 语义向量，提升精确匹配场景的召回率 |
| **生产 V5** | 重排序（Reranker） | 检索后加一层 Cross-Encoder 精排，提升 top-1 准确率 |
| **生产 V6** | 多租户 + 监控 | 按商家隔离知识库，接入日志 / 告警 / 统计面板 |

---

## 13. 面试追问与回答

### Q1：「为什么用 RAG 而不是微调？」

FAQ 知识是持续更新的（促销政策、退换货规则经常变），RAG 不需要重训模型，改 `faq.txt` 重跑一遍 `db_setup.py` 就行，分钟级生效。微调适合固化风格和语气，不适合知识频繁更新的场景。实际生产中两种可以结合：微调定制人格 + RAG 注入知识。

### Q2：「多轮记忆为什么放前端而不是后端？」

DEMO 阶段放前端是为了保持后端无状态（stateless），无状态服务更容易水平扩展 — 加个负载均衡器就能横向扩容，不需要做 session sticky。前端天然持有当前会话的完整上下文。生产环境的正确做法是放 Redis，前端只传 session_id，后端从 Redis 拉历史，这样刷新页面也不会丢对话。

### Q3：「ChromaDB 生产环境能用吗?」

ChromaDB 的定位是开发/小规模部署。它的优势是零配置、本地文件即数据库。但生产环境下：
- 并发写入能力有限（SQLite 写锁）
- 不支持分布式索引
- 没有内置的高可用方案

生产环境可切换到 **Milvus**（开源，支持分布式）、**Pinecone**（Serverless，免运维）或阿里云的 Elasticsearch + 向量插件。接口层保持一致，切换成本可控。

### Q4：「检索效果怎么保证和评估？」

当前 15 条 FAQ 规模小，纯语义检索效果足够好。上量后需要：
1. **混合检索**：BM25（精确匹配关键词）+ 语义向量（理解语义），取并集
2. **重排序（Reranker）**：检索 10 条，用 Cross-Encoder 精排取 top-2
3. **评估体系**：人工标注一批问答对的「正确答案」，计算 Recall@K
4. **反馈闭环**：收集用户「不满意」按钮的点击，定期分析 bad case

### Q5：「为什么 Embedding 从本地换到云端？」

本地 `sentence-transformers` 有四个问题：
1. 国内 Hugging Face 网络不可达，`import` 阶段就卡死
2. 进程被 `kill` 后 `.pyc` 缓存损坏，整个 Python 环境不可用
3. macOS 上 multiprocessing 的 `resource_tracker` 与模型加载有兼容性问题
4. 模型下载约 100MB，CI/CD 环境下每次都要等

切换到阿里云百炼后这些问题全部消失。1500 维的 Embedding 调 15 条 FAQ，API 调用量极少，成本几乎为零。

### Q6：「如果用户量从 1 人变成 10000 人，瓶颈在哪？」

| 瓶颈 | 表现 | 解决方案 |
|---|---|---|
| Embedding API 限流 | DashScope 有 QPS 限制 | 加请求队列、本地缓存常见问题的向量 |
| ChromaDB 读并发 | SQLite 读锁争抢 | 切换到 Milvus/Pinecone |
| DeepSeek API 延迟 | 单次调用 1-3 秒 | 流式输出（streaming）、前端先渲染骨架 |
| FAQ 知识过时 | 用户问新问题找不到答案 | 定期更新 `faq.txt`、加入人工反馈机制 |

### Q7：「为什么用 DeepSeek 而不是直接用 ChatGPT？」

1. **成本**：DeepSeek 的 API 价格远低于 GPT-4o
2. **中文能力**：DeepSeek 的中文理解和生成在电商场景下表现优秀
3. **合规**：国内业务用国内模型，数据不出境
4. **接口兼容**：DeepSeek 提供 OpenAI 兼容端点，一行代码切换，未来换模型零成本

---

## 附录：文件内容速查

### FAQ 知识库覆盖（15 条）

```
退换货 (6条)
├── 退换货申请流程
├── 退款到账时效
├── 运费承担规则
├── 超 7 天退换货政策
├── 商品破损 / 质量问题处理
└── 商品与描述不符处理

发票 (2条)
├── 电子发票开具方式
└── 公司抬头 / 信息修改

发货与物流 (4条)
├── 发货时效
├── 物流查询方式
├── 虚假签收处理
└── 物流信息停滞处理

订单与支付 (2条)
├── 地址 / 电话修改
└── 支付状态异常处理

人工客服 (1条)
└── 转人工方式 / 服务时间
```

### 完整请求/响应示例

**请求**（2 轮对话）：
```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role":"user","content":"你们有退货运费险吗？"},
      {"role":"assistant","content":"亲，我们暂时没有提供退货运费险哦～但如果是商品质量问题、发错货或运输破损导致的退换货，运费全部由我们承担，您不需要额外花钱。"},
      {"role":"user","content":"那怎么申请退货？"}
    ]
  }'
```

**响应**：
```json
{
  "answer": "亲，您可以在订单详情页点击\"申请售后\"，然后选择\"退货退款\"或\"换货\"，填写原因后提交就可以啦！审核通过后，我们会在1-3个工作日内安排上门取件哦～记得保持商品完好、配件齐全，不影响二次销售就行。退款会在收到退货后3-5个工作日原路返回。祝您购物愉快 🌸",
  "sources": [
    "我购买的商品不满意，如何申请退换货？",
    "退换货运费由谁承担？"
  ]
}
```
