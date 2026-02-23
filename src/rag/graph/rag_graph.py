from typing import TypedDict, List, Dict
import numpy as np

from langgraph.graph import StateGraph, END
from rag.llm.prompt import build_prompt

class RAGState(TypedDict):
    question: str
    query_vec: np.ndarray
    contexts: List[Dict]
    answer: str

def build_rag_graph(embedder, store, llm, top_k: int):
    def embed_node(state: RAGState) -> RAGState:
        vec = embedder.embed([state["question"]])
        return {**state, "query_vec": vec}

    def retrieve_node(state: RAGState) -> RAGState:
        contexts = store.search(state["query_vec"], top_k=top_k)
        return {**state, "contexts": contexts}

    def generate_node(state: RAGState) -> RAGState:
        prompt = build_prompt(state["question"], state["contexts"])
        text = llm.generate(prompt)
        # return only the tail (optional cleanup)
        return {**state, "answer": text}

    g = StateGraph(RAGState)
    g.add_node("embed", embed_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)

    g.set_entry_point("embed")
    g.add_edge("embed", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)

    return g.compile()