import os

# ============================================================
# API Key — 优先从环境变量读取，也可直接填写
# 复制 .env.example 为 .env 并填入你的 Key
# ============================================================
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "sk-your-dashscope-key")
# ============================================================

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# 1. 阿里云百炼 Embedding（云端，无需本地模型）
embeddings = DashScopeEmbeddings(
    model="text-embedding-v2",
    dashscope_api_key=DASHSCOPE_API_KEY,
)

# 2. 读取 faq.txt 并按问答对切分
with open("faq.txt", "r", encoding="utf-8") as f:
    content = f.read()

sections = [s.strip() for s in content.split("\n\n") if s.strip()]

# 3. 构建 Document 列表
documents = []
for i, section in enumerate(sections):
    question = section.split("\n")[0].replace("Q: ", "")
    documents.append(
        Document(
            page_content=section,
            metadata={"id": i, "question": question},
        )
    )

# 4. 向量化并持久化到本地 Chroma
vectordb = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./chroma_db",
)

print(f"✅ 成功将 {len(documents)} 条问答对写入向量数据库")
print(f"   存储路径: ./chroma_db")
print(f"   Embedding: DashScope text-embedding-v2（阿里云百炼）")
