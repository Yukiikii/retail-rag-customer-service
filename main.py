import os

# ============================================================
# API Key — 优先从环境变量读取，也可直接填写
# 复制 .env.example 为 .env 并填入你的 Key
# ============================================================
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "sk-your-dashscope-key")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-your-deepseek-key")
# ============================================================

from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma

app = FastAPI()

# CORS 跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 阿里云百炼 Embedding（云端，无需本地模型）
embeddings = DashScopeEmbeddings(
    model="text-embedding-v2",
    dashscope_api_key=DASHSCOPE_API_KEY,
)

# 本地 Chroma 向量库
vectordb = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# DeepSeek 客户端（兼容 OpenAI SDK）
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")

# --- 请求体：前端传来完整对话历史 ---
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]

# --- System Prompt 模板 ---
SYSTEM_TEMPLATE = """你是一个温柔、耐心、专业的电商客服助手。请严格根据以下【FAQ参考资料】回答用户问题。

要求：
- 语气温暖亲切，像一位贴心的朋友在帮忙
- 回答准确完整，严格基于上下文信息，不编造答案
- 如果参考资料中没有相关信息，礼貌告知用户你会帮他进一步核实
- 适当使用 emoji 让回复更亲切，但不要过度
- 回复末尾附加一句温暖的祝福语
- 注意结合对话历史理解用户的真实意图，尤其是指代词（如"它""那个""这个"）所指的内容

【FAQ参考资料】
{context}"""

@app.post("/api/chat")
async def chat(req: ChatRequest):
    history = req.messages

    # 1. 取用户最后一条消息，去知识库检索
    latest_query = history[-1].content
    docs = vectordb.similarity_search(latest_query, k=2)
    context = "\n\n".join(d.page_content for d in docs)

    # 2. 构建发送给 DeepSeek 的完整消息列表
    deepseek_messages = [
        {"role": "system", "content": SYSTEM_TEMPLATE.format(context=context)}
    ]
    for msg in history:
        deepseek_messages.append({"role": msg.role, "content": msg.content})

    # 3. 调用 DeepSeek
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=deepseek_messages,
        temperature=0.7,
        max_tokens=1024,
    )

    # 4. 返回
    return {
        "answer": resp.choices[0].message.content,
        "sources": [d.metadata.get("question", "") for d in docs],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
