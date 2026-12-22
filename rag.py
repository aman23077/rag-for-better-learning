"""Load course documents, split them into chunks, index them and retrieve.

Retrieval modes, so they can be compared:
  faiss   - meaning-based (vector) search
  bm25    - keyword search
  hybrid  - both, merged with reciprocal rank fusion
  rerank  - hybrid, then a cross-encoder re-reads the best candidates and re-sorts them
"""
import logging
import re
from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

MODES = ("faiss", "bm25", "hybrid", "rerank")
CHUNK_SIZE, CHUNK_OVERLAP = 800, 120
POOL = 20  # how many candidates each search contributes before fusion and reranking

logging.getLogger("pypdf").setLevel(logging.ERROR)


def load_pages(folder: str) -> list[Document]:
    """One Document per page, so every answer can cite a page."""
    pages = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() == ".pdf":
            texts = [page.extract_text() or "" for page in PdfReader(str(path)).pages]
        elif path.suffix.lower() in (".txt", ".md"):
            texts = path.read_text(encoding="utf-8").split("=== page ===")
        else:
            continue
        pages += [Document(page_content=text, metadata={"file": path.name, "page": number})
                  for number, text in enumerate(texts, 1) if text.strip()]
    if not pages:
        raise SystemExit(f"No readable .pdf, .txt or .md files in '{folder}'.")
    return pages


def split(pages: list[Document], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return splitter.split_documents(pages)


# filler words carry no meaning for keyword search
FILLER = set("a an and are as at be by can did do does for from has have how in into is it its of on or our should "
             "so than that the their them then there these they this those to was we were what when where which "
             "while who whom why will with would you your".split())


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in FILLER]


def fuse(rankings: list[list[Document]]) -> list[Document]:
    """Reciprocal rank fusion: a chunk ranked high in either list ends up high."""
    scores, found = {}, {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            key = (doc.metadata["file"], doc.metadata["page"], doc.page_content)
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
            found[key] = doc
    return [found[key] for key in sorted(scores, key=scores.get, reverse=True)]


class Retriever:
    def __init__(self, chunks, embeddings, reranker=None, pool: int = POOL):
        self.vectors = FAISS.from_documents(chunks, embeddings)
        self.keywords = BM25Retriever.from_documents(chunks, preprocess_func=words, k=pool)
        self.reranker = reranker  # function: (question, [texts]) -> [scores]
        self.pool = pool

    def search(self, question: str, mode: str = "rerank", k: int = 4) -> list[Document]:
        if mode == "faiss":
            return self.vectors.similarity_search(question, k=k)
        if mode == "bm25":
            return self.keywords.invoke(question)[:k]
        merged = fuse([self.vectors.similarity_search(question, k=self.pool), self.keywords.invoke(question)])
        if mode == "hybrid":
            return merged[:k]
        candidates = merged[:self.pool]
        scores = self.reranker(question, [d.page_content for d in candidates])
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)[:k]
        # keep the score: the agent uses it to spot questions the documents do not cover
        return [Document(page_content=candidates[i].page_content,
                         metadata={**candidates[i].metadata, "score": float(scores[i])}) for i in order]


class LocalEmbeddings(Embeddings):
    """Lets LangChain use a fastembed model."""

    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name)

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text):
        return next(iter(self.model.query_embed(text))).tolist()


def local_models():
    """Free search models that run on this computer. Downloaded once, then cached."""
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    encoder = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2")
    return LocalEmbeddings(), lambda question, texts: list(encoder.rerank(question, texts))
