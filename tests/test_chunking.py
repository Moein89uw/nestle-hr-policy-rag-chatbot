from hr_policy_chatbot.document_loader import PageText
from hr_policy_chatbot.chunking import chunk_pages


def test_chunk_pages_creates_metadata():
    pages = [PageText(page=1, source="sample.txt", text=" ".join(["policy"] * 60))]
    chunks = chunk_pages(pages, chunk_size_words=20, overlap_words=5)
    assert len(chunks) > 1
    assert chunks[0].page == 1
    assert chunks[0].source == "sample.txt"
