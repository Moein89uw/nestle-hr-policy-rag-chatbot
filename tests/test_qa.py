from hr_policy_chatbot.qa import answer_from_retrieval


def test_answer_includes_sources():
    results = [
        {
            "text": "Managers are responsible for hiring decisions with support from Human Resources.",
            "page": 2,
            "source": "sample.txt",
            "score": 0.8,
        }
    ]
    answer = answer_from_retrieval("Who is responsible for hiring decisions?", results)
    assert "Managers" in answer
    assert "Sources: p.2" in answer


def test_low_score_refuses_answer():
    answer = answer_from_retrieval("What is the cafeteria menu?", [{"text": "Unrelated.", "page": 1, "score": 0.0}])
    assert "I do not know" in answer
