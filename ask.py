"""Study from your documents:  python ask.py docs

    What is a deadlock?        answer with page citations
    /quiz deadlocks            5 multiple-choice questions
    /summary memory paging     study summary

No key and no Ollama?  python ask.py docs --search  shows the matching pages without a model.
"""
import sys

from dotenv import load_dotenv

from agent import GATE, NOT_FOUND, build_agent, cited_numbers
from llm import make_llm
from rag import Retriever, load_pages, local_models, split


def parse(line: str) -> dict:
    task = "answer"
    for name in ("quiz", "summary"):
        if line.startswith(f"/{name} "):
            task, line = name, line.split(" ", 1)[1].strip()
    return {"question": line, "query": line, "task": task}


def matches(retriever, question: str, gate: float | None = GATE) -> list[str]:
    """Search without a language model: the best pages, or nothing if none is close enough."""
    found = retriever.search(question, "rerank", 3)
    if gate is not None and found[0].metadata["score"] < gate:
        return []
    return [f"{d.metadata['file']}, page {d.metadata['page']}: {' '.join(d.page_content.split())[:220]}"
            for d in found]


def main():
    load_dotenv()
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = paths[0] if paths else "docs"
    llm = None if "--search" in sys.argv else make_llm()
    embeddings, reranker = local_models()
    retriever = Retriever(split(load_pages(folder)), embeddings, reranker)
    if llm is None:
        print("Search only. Ask a question. Empty line quits.")
        while line := input("\n> ").strip():
            print("\n".join(matches(retriever, line)) or NOT_FOUND)
        return
    agent = build_agent(retriever, llm)
    print("Ask a question, or /quiz <topic>, or /summary <topic>. Empty line quits.")
    while line := input("\n> ").strip():
        result = agent.invoke(parse(line))
        print(result["answer"])
        if result["answer"] != NOT_FOUND:
            for n in cited_numbers(result["answer"], len(result["docs"])):
                meta = result["docs"][n - 1].metadata
                print(f"  [{n}] {meta['file']}, page {meta['page']}")


if __name__ == "__main__":
    main()
