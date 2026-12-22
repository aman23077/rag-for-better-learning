"""Fast checks with stand-in models: nothing is downloaded and no model is called."""
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import benchmark
from agent import NOT_FOUND, TASKS, build_agent, cited_numbers
from ask import matches, parse
from llm import make_llm
from rag import MODES, Retriever, fuse, load_pages, split, words

QUESTION = "deadlock circular wait"


def word_overlap(question, texts):
    return [len(set(words(question)) & set(words(t))) for t in texts]


@pytest.fixture(scope="module")
def retriever():
    return Retriever(split(load_pages("docs")), DeterministicFakeEmbedding(size=64), word_overlap)


def run(retriever, replies, task="answer", gate=None, question=QUESTION):
    agent = build_agent(retriever, FakeListChatModel(responses=replies), gate=gate)
    return agent.invoke({"question": question, "query": question, "task": task})


def test_every_chunk_knows_its_page():
    assert {d.metadata["page"] for d in split(load_pages("docs"))} == {1, 2, 3, 4, 5, 6}


def test_empty_folder_is_reported(tmp_path):
    with pytest.raises(SystemExit):
        load_pages(str(tmp_path))


def test_keyword_search_ignores_filler_words():
    assert words("What is the Deadlock?") == ["deadlock"]


def test_fusion_rewards_appearing_in_both_lists():
    a, b, c = (Document(page_content=t, metadata={"file": "f", "page": i}) for i, t in enumerate("abc"))
    assert fuse([[a, b], [c, b]])[0] is b


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_returns_results(retriever, mode):
    assert 1 <= len(retriever.search(QUESTION, mode, k=3)) <= 3


def test_good_search_is_answered_at_once(retriever):
    result = run(retriever, ["YES", "Four conditions, including circular wait [1]."])
    assert result["tries"] == 1 and result["docs"][0].metadata["page"] == 4


def test_weak_search_is_rewritten_and_retried(retriever):
    result = run(retriever, ["NO", "deadlock conditions", "YES", "Circular wait [1]."])
    assert result["tries"] == 2 and result["query"] == "deadlock conditions"


def test_gives_up_instead_of_guessing(retriever):
    assert run(retriever, ["NO", "another query", "NO"])["answer"] == NOT_FOUND


def test_gate_refuses_without_calling_the_model(retriever):
    class Exploding:
        def invoke(self, prompt):
            raise AssertionError("the model must not be called")

    agent = build_agent(retriever, Exploding(), gate=1.0)
    result = agent.invoke({"question": "photosynthesis chlorophyll", "query": "photosynthesis chlorophyll"})
    assert result["answer"] == NOT_FOUND


@pytest.mark.parametrize("answer", ["Something [9].", "Something with no source."])
def test_answer_without_a_real_citation_is_refused(retriever, answer):
    assert run(retriever, ["YES", answer])["answer"] == NOT_FOUND


@pytest.mark.parametrize("task", ["quiz", "summary"])
def test_quiz_and_summary_read_more_passages(retriever, task):
    result = run(retriever, ["YES", "Result [1] [2]."], task=task)
    assert result["answer"].startswith("Result")
    assert len(result["docs"]) > TASKS["answer"][1]


def test_search_only_mode(retriever):
    assert "page 4" in matches(retriever, QUESTION, gate=None)[0]
    assert matches(retriever, "photosynthesis chlorophyll", gate=1.0) == []


def test_citation_parsing():
    assert cited_numbers("a [2] b [1]", 2) == [1, 2]
    assert cited_numbers("a [3]", 2) == []


def test_commands():
    assert parse("/quiz deadlocks") == {"question": "deadlocks", "query": "deadlocks", "task": "quiz"}
    assert parse("/summary paging")["task"] == "summary"
    assert parse("what is paging?")["task"] == "answer"


def test_gpt_needs_a_model_name(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    with pytest.raises(SystemExit):
        make_llm()


def test_scores_and_threshold():
    scores = benchmark.metrics([1, 2, 0, 1])
    assert scores == {"top1": 0.5, "top4": 0.75, "mrr": 0.625}
    low, high = benchmark.interval([1, 2, 0, 1], "top1", rounds=200)
    assert 0 <= low <= 0.5 <= high <= 1
    cut = benchmark.best_threshold([0.9, 0.8, 0.7], [0.1, 0.2, 0.3])
    assert benchmark.gate_scores([0.9], [0.1], cut)["balanced_accuracy"] == 1.0
