"""Streamlit chat interface."""
import streamlit as st

import config
import llm
from pipeline import RAGPipeline

st.set_page_config(page_title="知识库问答", layout="centered")
st.title("文档问答")
st.caption("回答附带编号，可展开参考来源核对原文。问题、相关片段和近期对话会发给模型服务。")


@st.cache_resource(show_spinner="正在加载检索模型和索引…", max_entries=1)
def load_pipeline(rerank: bool) -> RAGPipeline:
    return RAGPipeline(use_reranker=rerank)


if not config.CHUNKS_FILE.exists():
    st.info("还没有可用索引。请先运行 `python src/ingest.py`，然后刷新页面。")
    st.stop()


with st.sidebar:
    st.header("检索设置")
    top_k = st.slider("最多引用的片段数", 2, 10, config.FINAL_TOP_K)
    use_reranker = st.toggle("交叉编码器重排", value=True,
                             help="关闭后只使用 RRF 排序，不加载重排模型。")
    if use_reranker:
        st.caption(f"最高重排分低于 {config.LOW_RELEVANCE_THRESHOLD:g} 时拒答。分数不代表正确率。")
    else:
        st.caption("重排已关闭，低分拒答阈值不适用于 RRF 排序。")
    use_crag = st.toggle("CRAG 自纠错", value=False,
                         help="先过滤无关片段，必要时改写问题，重新检索并按原问题复审一次。")
    use_check = st.toggle("先核验再展示", value=False,
                          help="核对引用编号并让模型检查证据。失败时重写并复核一次。")
    if use_check or use_crag:
        st.caption("额外核验会增加模型调用次数和等待时间。")
    if st.button("清空对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if st.button("重新加载索引", use_container_width=True,
                 help="重新运行过 python src/ingest.py 之后点这里,应用会读取新索引"):
        load_pipeline.clear()  # Discard handles to the collection replaced by ingest.
        st.session_state.messages = []
        st.rerun()

try:
    pipe = load_pipeline(use_reranker)
    st.sidebar.text(f"已索引 {pipe.retriever.collection.count()} 个文本块")
except Exception:
    st.error("初始化失败，请检查模型下载和本地索引，或尝试关闭重排。")
    st.stop()


if "messages" not in st.session_state:
    st.session_state.messages = []


def render_stream(tokens):
    output = st.empty()
    answer = ""
    for token in tokens:
        answer += token
        output.text(answer)
    return answer


def show_sources(chunks: list[dict]):
    with st.expander(f"参考来源({len(chunks)} 块)"):
        for i, c in enumerate(chunks, 1):
            score = f" · 重排分 {c['rerank_score']:.3f}" if "rerank_score" in c else ""
            st.text(f"[{i}] {c['source']} · 第{c['chunk_index']}块{score}")
            st.text(c["text"])


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.text(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])


if question := st.chat_input("输入你的问题…"):
    with st.chat_message("user"):
        st.text(question)

    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages]
    with st.chat_message("assistant"):
        try:
            with st.spinner("检索并核验回答中…" if use_check else "检索中…"):
                search_query, chunks, answer = pipe.ask(
                    question, history, top_k=top_k,
                    use_reranker=use_reranker, use_crag=use_crag, use_check=use_check,
                )
            if search_query != question:
                st.text(f"检索查询已改写为:{search_query}")
            full_answer = render_stream(answer)
            if chunks:
                show_sources(chunks)
        except llm.ModelError as exc:
            st.error(str(exc))
            st.stop()
        except Exception:
            st.error("问答未完成。请检查模型配置、网络和索引后重试。")
            st.stop()

    # Only completed turns should be sent to the follow-up rewriter.
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": full_answer, "sources": chunks}
    )
