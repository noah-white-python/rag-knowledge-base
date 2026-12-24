"""Publish each Chroma collection together with its matching BM25 corpus."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import config


def _batches(chunks, size):
    for start in range(0, len(chunks), size):
        yield chunks[start:start + size]


def _verify(collection, chunks: list[dict], batch_size: int):
    """Check actual content as well as counts. Chroma may return IDs in any order."""
    if (not chunks or collection.count() != len(chunks)
            or len({c["id"] for c in chunks}) != len(chunks)):
        raise ValueError("索引块数不一致或 ID 重复，请重新构建索引")
    for batch in _batches(chunks, batch_size):
        rows = collection.get(ids=[c["id"] for c in batch], include=["documents", "metadatas"])
        actual = {
            key: (text, (meta or {}).get("source"), (meta or {}).get("chunk_index"))
            for key, text, meta in zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True)
        }
        expected = {c["id"]: (c["text"], c["source"], c["chunk_index"]) for c in batch}
        if actual != expected:
            raise ValueError("向量库与本地文本块不一致，请重新构建索引")


def _publish(snapshot: dict):
    # A same-directory rename avoids partially written files and cross-device moves.
    path = config.CHUNKS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with tmp as f:
            json.dump(snapshot, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def write_index(client, model, chunks: list[dict]) -> str:
    """Build in isolation. Existing readers may still be using older collections."""
    if not chunks:
        raise ValueError("不能发布空索引")
    name = f"{config.COLLECTION_NAME}_{uuid4().hex}"
    collection = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    batch_size = min(128, client.get_max_batch_size())
    for batch in _batches(chunks, batch_size):
        texts = [c["text"] for c in batch]
        vectors = model.encode(texts, batch_size=32, normalize_embeddings=True,
                               show_progress_bar=False)
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=vectors.tolist(),
            documents=texts,
            metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in batch],
        )
    _verify(collection, chunks, batch_size)
    _publish({"format": 1, "collection": name,
              "embedding_model": str(config.EMBEDDING_MODEL), "chunks": chunks})
    return name


def read_index(client):
    """Read a single snapshot, including the original list-only chunks.json format."""
    snapshot = json.loads(config.CHUNKS_FILE.read_text(encoding="utf-8"))
    if isinstance(snapshot, list):
        name, chunks = config.COLLECTION_NAME, snapshot
    elif isinstance(snapshot, dict) and snapshot.get("format") == 1:
        if os.path.normpath(snapshot["embedding_model"]) != os.path.normpath(config.EMBEDDING_MODEL):
            raise ValueError("向量模型与建库时不同，请重新构建索引")
        name, chunks = snapshot["collection"], snapshot["chunks"]
    else:
        raise ValueError("无法识别索引格式，请重新构建索引")
    collection = client.get_collection(name=name)
    _verify(collection, chunks, min(128, client.get_max_batch_size()))
    return collection, chunks
