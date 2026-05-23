from hr_policy_chatbot.document_loader import PageText
from hr_policy_chatbot.chunking import chunk_pages
from hr_policy_chatbot.vector_index import TfidfPolicyIndex


def test_tfidf_retrieval_finds_relevant_chunk():
    pages = [
        PageText(page=1, source="sample.txt", text="Managers make hiring decisions with support from human resources."),
        PageText(page=2, source="sample.txt", text="The workplace should support safety, respect, and development."),
    ]
    chunks = chunk_pages(pages, chunk_size_words=25, overlap_words=5)
    index = TfidfPolicyIndex().build(chunks)
    results = index.query("Who makes hiring decisions?", k=1)
    assert results[0]["page"] == 1
    assert results[0]["score"] > 0
