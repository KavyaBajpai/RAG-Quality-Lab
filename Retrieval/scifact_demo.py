import json
import math
import re
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings, ChatOllama
from pydantic import BaseModel

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(__file__).parent / "data" / "scifact"
INDEX_DIR = Path(__file__).parent / "faiss_index_scifact"
TOP_K = 10
NUM_QUESTIONS = 300
USE_MULTI_QUERY = True


class NomicEmbeddings(OllamaEmbeddings):
    def embed_documents(self, texts):
        return super().embed_documents(["search_document: " + t for t in texts])

    def embed_query(self, text):
        return super().embed_query("search_query: " + text)


def tokenize(text):
    return re.findall(r"\w+", text.lower())


# ---------- 1. Load the benchmark ----------
docs = []
for line in open(DATA_DIR / "corpus.jsonl", encoding="utf-8"):
    row = json.loads(line)
    docs.append(Document(page_content=row["title"] + ". " + row["text"], metadata={"doc_id": str(row["_id"])}))

all_queries = {}
for line in open(DATA_DIR / "queries.jsonl", encoding="utf-8"):
    row = json.loads(line)
    all_queries[str(row["_id"])] = row["text"]

relevant = {}
for line in open(DATA_DIR / "qrels_test.tsv", encoding="utf-8").readlines()[1:]:
    query_id, doc_id, score = line.strip().split("\t")
    if query_id not in relevant:
        relevant[query_id] = set()
    relevant[query_id].add(doc_id)

test_ids = list(relevant.keys())[:NUM_QUESTIONS]
print(f"{len(docs)} documents, {len(test_ids)} test questions\n")

# ---------- 2. Build (or continue building) the FAISS index ----------
embeddings = NomicEmbeddings(model="nomic-embed-text")
vector_store = None
done = 0
if INDEX_DIR.exists():
    vector_store = FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)
    done = vector_store.index.ntotal

if done < len(docs):
    print(f"Embedding documents {done}..{len(docs)} (about an hour on the first run; it saves progress and can be resumed)")
    for i in range(done, len(docs), 50):
        batch = docs[i:i + 50]
        if vector_store is None:
            vector_store = FAISS.from_documents(batch, embeddings)
        else:
            vector_store.add_documents(batch)
        if (i // 50) % 10 == 0:
            vector_store.save_local(str(INDEX_DIR))
            print(f"   embedded {i + len(batch)}/{len(docs)}")
    vector_store.save_local(str(INDEX_DIR))
print("FAISS index ready\n")

# ---------- 3. The retrievers. Each returns a list of doc_ids ----------
bm25 = BM25Retriever.from_documents(docs, preprocess_func=tokenize)


def bm25_search(query, k):
    scores = bm25.vectorizer.get_scores(tokenize(query))
    best = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:k]
    results = []
    for i in best:
        results.append(docs[i].metadata["doc_id"])
    return results


def vector_search(query, k):
    results = []
    for doc in vector_store.similarity_search(query, k=k):
        results.append(doc.metadata["doc_id"])
    return results


def mmr_search(query, k):
    results = []
    for doc in vector_store.max_marginal_relevance_search(query, k=k, fetch_k=50, lambda_mult=0.5):
        results.append(doc.metadata["doc_id"])
    return results


def fuse(result_lists, weights, k):
    scores = {}
    for results, weight in zip(result_lists, weights):
        for rank, doc_id in enumerate(results):
            scores[doc_id] = scores.get(doc_id, 0) + weight / (60 + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)[:k]


def hybrid_search(query, k):
    return fuse([bm25_search(query, 50), vector_search(query, 50)], [0.5, 0.5], k)


class SearchQueries(BaseModel):
    queries: list[str]


llm = ChatOllama(model="llama3.2", temperature=0)
rewrite_prompt = ChatPromptTemplate.from_messages([
    ('system', "You help search a collection of scientific paper abstracts. Rewrite the user's claim as 3 different search queries that use different words, so that together they find the abstracts that support or refute it."),
    ('human', "{question}")
])
rewrite_chain = rewrite_prompt | llm.with_structured_output(SearchQueries)


def multi_query_search(query, k):
    queries = [query] + rewrite_chain.invoke({"question": query}).queries
    result_lists = []
    weights = []
    for q in queries:
        result_lists.append(vector_search(q, k))
        weights.append(1)
    return fuse(result_lists, weights, k)


retrievers = {
    "BM25": bm25_search,
    "Vector": vector_search,
    "Hybrid": hybrid_search,
    "MMR": mmr_search,
}
if USE_MULTI_QUERY:
    retrievers["Multi-query"] = multi_query_search


# ---------- 4. Metrics (binary relevance from the qrels) ----------
def calculate_metrics(result_ids, correct_ids, k):
    found = 0
    first_rank = None
    dcg = 0
    for rank, doc_id in enumerate(result_ids, start=1):
        if doc_id in correct_ids:
            found = found + 1
            dcg = dcg + 1 / math.log2(rank + 1)
            if first_rank is None:
                first_rank = rank

    ideal_dcg = 0
    for rank in range(1, min(len(correct_ids), k) + 1):
        ideal_dcg = ideal_dcg + 1 / math.log2(rank + 1)

    return {
        "Hit": 1 if found > 0 else 0,
        "Precision": found / k,
        "Recall": found / len(correct_ids),
        "MRR": 1 / first_rank if first_rank else 0,
        "nDCG": dcg / ideal_dcg,
    }


# ---------- 5. Run the benchmark ----------
totals = {}
times = {}
for name in retrievers:
    totals[name] = {"Hit": 0, "Precision": 0, "Recall": 0, "MRR": 0, "nDCG": 0}
    times[name] = 0

for n, query_id in enumerate(test_ids, start=1):
    query = all_queries[query_id]
    for name, search in retrievers.items():
        start = time.perf_counter()
        result_ids = search(query, TOP_K)
        times[name] = times[name] + time.perf_counter() - start

        metrics = calculate_metrics(result_ids, relevant[query_id], TOP_K)
        for key in metrics:
            totals[name][key] = totals[name][key] + metrics[key]

    if n <= 3:
        print(f"Example question {n}: {query}")
        print(f"   correct documents: {', '.join(relevant[query_id])}")
        for name, search in retrievers.items():
            if name != "Multi-query":
                print(f"   {name:8s} top 3: {', '.join(search(query, 3))}")
        print()
    if n % 25 == 0:
        print(f"   {n}/{len(test_ids)} questions done")

print()
print("=" * 90)
print(f"RESULTS on SciFact ({len(test_ids)} questions, K = {TOP_K})")
print("=" * 90)
print(f"{'':14s}{'Hit@10':>10s}{'P@10':>10s}{'Recall@10':>12s}{'MRR@10':>10s}{'nDCG@10':>10s}{'ms/query':>12s}")
for name in retrievers:
    row = f"{name:14s}"
    for key in ["Hit", "Precision", "Recall", "MRR", "nDCG"]:
        width = 12 if key == "Recall" else 10
        row = row + f"{totals[name][key] / len(test_ids):>{width}.3f}"
    row = row + f"{times[name] / len(test_ids) * 1000:>12.0f}"
    print(row)
