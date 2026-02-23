def build_prompt(question: str, contexts: list[dict]) -> str:
    context_block = "\n\n".join(
        [f"[Source: {c['source']} | score={c['score']:.3f}]\n{c['text']}" for c in contexts]
    )
    return f"""You are a helpful assistant. Use ONLY the context to answer.
If the answer isn't in the context, say you don't know.

Context:
{context_block}

Question: {question}
Answer:"""