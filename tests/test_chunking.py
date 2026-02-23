from rag.data.chunking import chunk_text

def test_chunk_text_nonempty():
    chunks = chunk_text("hello world " * 200, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) > 0 for c in chunks)