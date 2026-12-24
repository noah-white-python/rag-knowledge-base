"""Rebuild the local index without deleting the active collection."""

# Load .env before Hugging Face libraries read HF_ENDPOINT.
import config

from chunker import chunk_documents
from index_store import write_index


def build_index():
    from loader import load_documents

    docs = load_documents()
    if not docs:
        print(f"data/ 目录下没有可用文档,请先放入 txt/md/pdf 文件:{config.DATA_DIR}")
        return
    chunks = chunk_documents(docs)
    if not chunks:
        print("切块结果为空(文档可能只有标题没有正文),没有可入库的内容")
        return
    print(f"\n共 {len(chunks)} 个文本块,开始向量化…")

    import chromadb
    from sentence_transformers import SentenceTransformer

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    name = write_index(client, SentenceTransformer(config.EMBEDDING_MODEL), chunks)
    print(f"\n索引构建完成：{len(chunks)} 块已入库 → {config.CHROMA_DIR} / {name}")


if __name__ == "__main__":
    build_index()
