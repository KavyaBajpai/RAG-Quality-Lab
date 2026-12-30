import json
import re
import sys
import warnings
from pathlib import Path 

warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_ollama import OllamaEmbeddings, ChatOllama
from pydantic import BaseModel

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(__file__).parent / "data"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4
INDEX_DIR = Path(__file__).parent / f"faiss_index_{CHUNK_SIZE}"


class NomicEmbeddings(OllamaEmbeddings):
    def embed_documents(self, texts):
        return super().embed_documents(["search_document: " + t for t in texts])

    def embed_query(self, text):
        return super().embed_query("search_query: " + text)


def tokenize(text):
    return re.findall(r"\w+", text.lower())


# ---------- 1. Load and chunk the articles ----------
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
chunks = []
for file in sorted(DATA_DIR.glob("*.txt")):
    text = file.read_text(encoding="utf-8")
    chunks = chunks + splitter.create_documents([text], metadatas=[{"source": file.stem}])
print(f"{len(chunks)} chunks from {len(list(DATA_DIR.glob('*.txt')))} articles\n")

# ---------- 2. Build (or load) the FAISS index ----------
embeddings = NomicEmbeddings(model="nomic-embed-text")
if INDEX_DIR.exists():
    vector_store = FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)
    print("Loaded FAISS index from disk\n")
else:
    print("Embedding all chunks (first run only, takes a minute or two)...")
    # vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store = FAISS.from_documents(chunks[:50], embeddings)
    for i in range(50, len(chunks), 50):
        vector_store.add_documents(chunks[i:i + 50])
        print(f"   embedded {min(i + 50, len(chunks))}/{len(chunks)}")
    vector_store.save_local(str(INDEX_DIR))
    print("Saved FAISS index\n")

# ---------- 3. The retrievers ----------
bm25_retriever = BM25Retriever.from_documents(chunks, k=TOP_K, preprocess_func=tokenize)

vector_retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": TOP_K, "fetch_k": 20, "lambda_mult": 0.5},
)

hybrid_retriever = EnsembleRetriever(retrievers=[bm25_retriever, vector_retriever], weights=[0.5, 0.5])


class SearchQueries(BaseModel):
    queries: list[str]


llm = ChatOllama(model="llama3.2", temperature=0)
rewrite_prompt = ChatPromptTemplate.from_messages([
    ('system', "You help search a set of encyclopedia articles about the Solar System. Rewrite the user's question as 3 different search queries that use different words, so that together they find more relevant passages."),
    ('human', "{question}")
])
rewrite_chain = rewrite_prompt | llm.with_structured_output(SearchQueries)


def multi_query_search(question):
    queries = [question] + rewrite_chain.invoke({"question": question}).queries

    scores = {}
    docs = {}
    for query in queries:
        results = vector_retriever.invoke(query)
        for rank, doc in enumerate(results):
            key = doc.page_content
            scores[key] = scores.get(key, 0) + 1 / (60 + rank + 1)
            docs[key] = doc

    best_keys = sorted(scores, key=scores.get, reverse=True)
    return [docs[key] for key in best_keys]


multi_query_retriever = RunnableLambda(multi_query_search)

retrievers = {
    "BM25": bm25_retriever,
    "Vector": vector_retriever,
    "Hybrid": hybrid_retriever,
    "MMR": mmr_retriever,
    "Multi-query": multi_query_retriever,
} 

# ---------- 4. Run every retriever on every test question ----------
questions = json.loads((DATA_DIR / "test_questions_1.json").read_text(encoding="utf-8"))

hits = {}
for name in retrievers:
    hits[name] = {}

for q in questions:
    print("=" * 90)
    print(f"[{q['type']}] {q['question']}")
    print(f"   expected: {', '.join(q['expected_sources'])}  (chunk must contain \"{q['answer_text']}\")")
    print("=" * 90)

    for name, retriever in retrievers.items():
        results = retriever.invoke(q["question"])[:TOP_K]

        hit = False
        found_sources = set()
        for doc in results:
            if doc.metadata["source"] in q["expected_sources"]:
                found_sources.add(doc.metadata["source"])
                if q["answer_text"].lower() in doc.page_content.lower():
                    hit = True

        if q["type"] not in hits[name]:
            hits[name][q["type"]] = 0
        if hit:
            hits[name][q["type"]] = hits[name][q["type"]] + 1

        mark = "✓" if hit else "✗"
        sources = ", ".join(doc.metadata["source"] for doc in results)
        line = f"   {name:12s} {mark}   top {TOP_K}: {sources}"
        if q["type"] in ["broad", "vague"]:
            line = line + f"   (found {len(found_sources)}/{len(q['expected_sources'])} expected articles)"
        print(line)
    print()

# ---------- 5. Summary ----------
types = []
for q in questions:
    if q["type"] not in types:
        types.append(q["type"])

print("=" * 90)
print("SUMMARY: hits per question type")
print("=" * 90)
header = f"{'':14s}"
for t in types:
    count = len([q for q in questions if q["type"] == t])
    header = header + f"{t + ' (' + str(count) + ')':>16s}"
print(header + f"{'TOTAL':>10s}")

for name in retrievers:
    row = f"{name:14s}"
    total = 0
    for t in types:
        row = row + f"{hits[name].get(t, 0):>16d}"
        total = total + hits[name].get(t, 0)
    print(row + f"{str(total) + '/' + str(len(questions)):>10s}")
