"""Shared retrieval and answer pipeline for the CLI and web interface."""
import math
import re

import config
import llm


NO_EVIDENCE = "知识库中没有找到相关信息。请补充关键词或换个问法。"
LOW_SCORE = "检索结果与问题的相关性过低，暂不作答。请补充更具体的关键词。"
NOT_VERIFIED = "没有足够依据核实回答，请查看原始资料或换个问法。"


def low_confidence(chunks: list[dict]) -> bool:
    """The reranker threshold is meaningless for RRF scores."""
    if not chunks or "rerank_score" not in chunks[0]:
        return False
    score = chunks[0]["rerank_score"]
    return not math.isfinite(score) or score < config.LOW_RELEVANCE_THRESHOLD


def _checked_answer(question: str, chunks: list[dict], history: list[dict]) -> str:
    """Buffer both attempts so the UI never prints a rejected draft."""
    for strict in (False, True):
        draft = "".join(llm.answer_stream(question, chunks, history, strict=strict)).strip()
        if draft.rstrip("。.!！") == "知识库中没有找到相关信息":
            return NO_EVIDENCE
        refs = re.findall(r"\[([0-9]+)\]", draft)
        allowed = {str(i) for i in range(1, len(chunks) + 1)}
        if not refs or not set(refs).issubset(allowed):
            continue
        if llm.verify_answer(question, chunks, draft).get("supported") is True:
            return draft
    return NOT_VERIFIED


class RAGPipeline:
    def __init__(self, use_reranker: bool = True):
        from retriever import Retriever

        self.retriever = Retriever()
        self.reranker = None
        if use_reranker:
            from reranker import Reranker
            self.reranker = Reranker()

    def retrieve(self, query: str, top_k: int = config.FINAL_TOP_K,
                 use_reranker: bool = True) -> list[dict]:
        """Retrieve candidates and optionally rerank them before selecting top_k."""
        candidates = self.retriever.search(query)
        if self.reranker and use_reranker:
            return self.reranker.rerank(query, candidates, top_k)
        return candidates[:top_k]

    def crag_filter(self, query: str, chunks: list[dict], top_k: int,
                    use_reranker: bool) -> tuple[list[dict], str | None]:
        """Filter irrelevant chunks; rewrite and retry once if none remain."""
        def relevant(candidates):
            if not candidates or low_confidence(candidates):
                return []
            # Grade against the original standalone question, even after rewriting.
            keep = llm.grade_chunks(query, candidates)
            return [c for c, ok in zip(candidates, keep, strict=True) if ok]

        good = relevant(chunks)
        if good:
            return good, None
        rewritten = llm.rewrite_query(query)
        retry = self.retrieve(rewritten, top_k, use_reranker)
        return relevant(retry), rewritten

    def ask(self, question: str, history: list[dict] | None = None,
            top_k: int = config.FINAL_TOP_K, use_reranker: bool = True,
            use_crag: bool = False, use_check: bool = False):
        """Return the search query, selected chunks, and an answer iterator."""
        history = history or []
        standalone = search_query = llm.condense_question(history, question)
        chunks = self.retrieve(search_query, top_k, use_reranker)
        if use_crag and chunks:
            chunks, rewritten = self.crag_filter(search_query, chunks, top_k, use_reranker)
            if rewritten:
                search_query = rewritten
        if not chunks:
            return search_query, [], iter([NO_EVIDENCE])
        if low_confidence(chunks):
            return search_query, [], iter([LOW_SCORE])
        if use_check:
            checked = _checked_answer(standalone, chunks, history)
            return search_query, chunks, iter([checked])
        return search_query, chunks, llm.answer_stream(question, chunks, history)
