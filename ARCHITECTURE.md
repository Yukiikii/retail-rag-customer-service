# 电商智能客服系统 — 架构文档

## 1. 项目概览

一个基于 **RAG（检索增强生成）** 架构的电商智能客服系统。用户通过微信风格聊天界面提问，系统从本地 FAQ 知识库中检索相关内容，交由 DeepSeek 大模型生成自然、温柔的客服回复。

| 维度 | 选型 |
|---|---|
| 项目类型 | 单机 DEMO，可平滑演进到生产环境 |
| 前端 | 纯 HTML/CSS/JS（单文件，300 行） |
| 后端 | Python FastAPI + uvicorn |
| 知识库 | 15 条中文电商 FAQ，纯文本文件 |
| 向量化 | 阿里云百炼 DashScope `text-embedding-v2`（1536 维） |
| 向量存储 | ChromaDB（本地持久化，SQLite） |
| 对话生成 | DeepSeek `deepseek-chat`（兼容 OpenAI SDK） |
| 跨域 | FastAPI CORSMiddleware，全开 |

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
├── venv/                  # 🐍 Python 虚拟环境
├── ARCHITECTURE.md        # 📖 本文档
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
                                                    │ similarity_search
                                                    ▼
                                           ┌──────────────────┐
                                           │   chroma_db/     │
                                           │   (ChromaDB)     │
                                           └──────────────────┘
                                                    │
                                                    │ top-2 FAQ
                                                    ▼
                                           ┌──────────────────┐
                                           │   DeepSeek API   │
                                           │  deepseek-chat    │
                                           └──────────────────┘
```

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
│      ...全部 chatHistory                                       │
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

采用 **无状态 RESTful 架构**：后端不存会话，前端维护 `chatHistory[]` 数组，每次请求将完整历史发送给后端。

```
第1轮:
  chatHistory = [{role:"user", content:"有运费险吗？"}]
  → AI: "没有哦，但质量问题的退货运费我们承担"
  chatHistory = [..., {role:"assistant", content:"没有哦..."}]

第2轮:
  chatHistory = [
    {role:"user", content:"有运费险吗？"},
    {role:"assistant", content:"没有哦，但质量问题的退货运费我们承担"},
    {role:"user", content:"那怎么申请退货？"}      ← "那"指代上文
  ]
  → AI 理解上下文，回答退货申请流程 ✅
```

---

## 5. 核心模块

### 5.1 `faq.txt` — 知识库源文件

- **格式**：`Q:` / `A:` 问答对，空行分隔
- **数量**：15 条
- **覆盖领域**：退换货（6条）、发票（2条）、发货（2条）、物流（2条）、订单（2条）、人工客服（1条）

```
Q: 我购买的商品不满意，如何申请退换货？
A: 您可以在订单详情页点击"申请售后"...

Q: 退货后多久能收到退款？
A: 我们收到退货并完成质检后...
```

### 5.2 `db_setup.py` — 离线入库脚本

| 步骤 | 说明 |
|---|---|
| 读取 `faq.txt` | 按空行切分，提取 `Q:` 行作为元数据 |
| 向量化 | DashScope `text-embedding-v2`（云端 API，1536 维） |
| 存储 | ChromaDB，持久化到 `./chroma_db/` |

输出格式：
```
✅ 成功将 15 条问答对写入向量数据库
   存储路径: ./chroma_db
   Embedding: DashScope text-embedding-v2（阿里云百炼）
```

### 5.3 `main.py` — FastAPI 后端

| 组件 | 技术 | 用途 |
|---|---|---|
| Web 框架 | FastAPI + uvicorn | 提供 REST API，端口 8000 |
| CORS | CORSMiddleware | 允许前端跨域请求 |
| Embedding | DashScopeEmbeddings | 查询时编码用户问题 |
| 向量库 | Chroma (langchain wrapper) | 语义检索 `similarity_search` |
| LLM 客户端 | openai.OpenAI | 调用 DeepSeek API |
| 数据模型 | Pydantic `BaseModel` | `Message(role, content)` / `ChatRequest(messages)` |

**API 接口**：

```
POST /api/chat
Content-Type: application/json

Request:
{
  "messages": [
    {"role": "user", "content": "有运费险吗？"},
    {"role": "assistant", "content": "没有哦..."},
    {"role": "user", "content": "那怎么申请退货？"}
  ]
}

Response:
{
  "answer": "亲，您可以在订单详情页点击...",
  "sources": [
    "我购买的商品不满意，如何申请退换货？",
    "退换货运费由谁承担？"
  ]
}
```

**Prompt 设计**：

```
[System] 你是一个温柔、耐心、专业的电商客服助手。
         请严格根据以下【FAQ参考资料】回答用户问题。
         要求：温暖亲切、基于上下文、不编造、适度emoji、注意指代词

         【FAQ参考资料】
         {动态注入的 top-2 FAQ 内容}

[User]   用户第1轮问题
[Assistant] AI第1轮回答
[User]   用户第2轮问题（当前）
```

关键点：FAQ 上下文注入 `system` 角色，对话历史原样拼接，模型同时拥有知识库 + 记忆。

### 5.4 `index.html` — 聊天前端

| 特性 | 实现 |
|---|---|
| 视觉风格 | 微信绿 (#07C160) 顶栏、气泡尖角、对话背景纹理 |
| 消息渲染 | 用户右侧绿泡 👤、AI 左侧白泡 🤖 |
| 加载动画 | 三点跳动 (typing dots) |
| 输入交互 | Enter 发送、Shift+Enter 换行、自适应高度 |
| 多轮记忆 | `chatHistory[]` 全局数组，闭环读写 |
| 错误处理 | 网络异常 + HTTP 错误 均有友好提示 |
| 响应式 | 手机框 430px + 滚动条美化 |

---

## 6. 关键技术决策

| 决策 | 选择 | 原因 |
|---|---|---|
| Embedding 方案 | DashScope 云端 API | 放弃本地 `sentence-transformers`（`all-MiniLM-L6-v2`），避免 Hugging Face 网络问题、`.pyc` 缓存损坏、模型维度不兼容 |
| 向量存储 | ChromaDB | 轻量级，零配置，SQLite 持久化，支持 LangChain 无缝集成 |
| LLM 调用方式 | OpenAI 兼容 SDK | DeepSeek 官方提供 OpenAI 兼容端点，无需额外适配 |
| 多轮记忆 | 前端维护 `chatHistory[]` | 无状态后端更易水平扩展，职责清晰，前端天然持有会话上下文 |
| 单文件前端 | 纯 HTML/CSS/JS | 零构建步骤，浏览器直接打开，适合 DEMO 演示 |
| API Key 管理 | 代码顶部明文 | DEMO 阶段便捷优先；生产环境应改用环境变量或密钥管理服务 |

---

## 7. 运行方式

```bash
# 1. 激活虚拟环境
cd deepseek-customer-service
source venv/bin/activate

# 2. 构建 FAQ 向量库（仅首次 / FAQ 内容变更时）
python db_setup.py

# 3. 启动后端
python main.py
# → Uvicorn running on http://0.0.0.0:8000

# 4. 打开前端
open index.html
```

---

## 8. 依赖清单

| 包名 | 版本 | 用途 |
|---|---|---|
| `fastapi` | 0.136+ | Web 框架 |
| `uvicorn` | 0.49+ | ASGI 服务器 |
| `openai` | 2.41+ | DeepSeek API 客户端 |
| `dashscope` | 1.25+ | 阿里云百炼 SDK |
| `langchain-community` | 0.4+ | DashScopeEmbeddings + Chroma 封装 |
| `langchain-core` | 1.4+ | Document 数据结构 |
| `chromadb` | 1.5+ | 向量数据库 |

完整安装：
```bash
pip install dashscope langchain-community chromadb openai uvicorn fastapi
```

---

## 9. 演进路线

| 阶段 | 改动 | 说明 |
|---|---|---|
| **当前 DEMO** | — | 单机运行，本地 ChromaDB，双云端 API |
| **生产 V1** | 环境变量 + Docker | API Key 移入 `.env`，容器化部署 |
| **生产 V2** | 会话管理 | Redis 存储 `chatHistory`，支持断线重连 |
| **生产 V3** | FAQ 管理后台 | 增删改 FAQ 后自动重建向量库 |
| **生产 V4** | 多租户 + 监控 | 按商家隔离知识库，接入日志/告警/统计 |
