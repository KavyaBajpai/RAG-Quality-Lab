import hashlib
import html
import io
import json
import math
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
import streamlit as st

# from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
# from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.embeddings import Embeddings
from langchain_groq import ChatGroq
from fastembed import TextEmbedding
from pydantic import BaseModel
from pypdf import PdfReader


DATA_DIR = Path(__file__).parent / "data"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
INDEX_DIR = Path(__file__).parent / f"faiss_index_{CHUNK_SIZE}"
FETCH_K = 20

SCIFACT_DIR = DATA_DIR / "scifact"
SCIFACT_INDEX_DIR = Path(__file__).parent / "faiss_index_scifact"
LLM_TIMEOUT = 60
ANSWER_TIMEOUT = 180
# ANSWER_SECONDS = 25
# JUDGE_SECONDS = 8
ANSWER_SECONDS = 2
JUDGE_SECONDS = 1
ALLOW_BUILD = True
MAX_UPLOAD_CHARS = 100000
GROQ_MODEL = "openai/gpt-oss-120b"
EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
EMBED_CACHE = Path(__file__).parent.parent / ".fastembed_cache"

METHODS = ["BM25", "Vector", "Hybrid", "MMR", "Multi-query"]
CHUNKING_METHODS = ["Recursive", "Fixed-size", "Semantic"]

PLANET_COLORS = {
    "sun": "#f59f00", "mercury": "#868e96", "venus": "#e8590c", "earth": "#1c7ed6", "moon": "#adb5bd",
    "mars": "#c92a2a", "jupiter": "#a0522d", "saturn": "#d4a017", "uranus": "#15aabf", "neptune": "#3b5bdb",
}

STOP_WORDS = {"the", "a", "an", "is", "it", "of", "on", "in", "to", "and", "what", "which", "how", "does",
              "did", "why", "there", "be", "could", "its", "like", "one", "from", "when", "where", "else", "have"}


# class NomicEmbeddings(OllamaEmbeddings):
#     def embed_documents(self, texts):
#         return super().embed_documents(["search_document: " + t for t in texts])
#
#     def embed_query(self, text):
#         return super().embed_query("search_query: " + text)
class NomicEmbeddings(Embeddings):
    def __init__(self):
        self.model = TextEmbedding(model_name=EMBED_MODEL, cache_dir=str(EMBED_CACHE))

    def embed_documents(self, texts):
        prefixed = []
        for t in texts:
            prefixed.append("search_document: " + t)
        vectors = []
        for vector in self.model.embed(prefixed):
            vectors.append(vector.tolist())
        return vectors

    def embed_query(self, text):
        for vector in self.model.embed(["search_query: " + text]):
            return vector.tolist()


@st.cache_resource(show_spinner="Loading the embedding model (nomic-embed-text)...")
def load_embeddings():
    return NomicEmbeddings()


def load_llm(timeout):
    return ChatGroq(model=GROQ_MODEL, temperature=0, api_key=st.secrets["GROQ_API_KEY"], timeout=timeout, max_retries=6)


class SearchQueries(BaseModel):
    queries: list[str]


def tokenize(text):
    return re.findall(r"\w+", text.lower())


# ---------- Chunking the Solar System articles ----------
def solar_index_dir(method, size, overlap, threshold):
    if method == "Recursive" and size == CHUNK_SIZE and overlap == CHUNK_OVERLAP:
        return INDEX_DIR
    if method == "Semantic":
        return Path(__file__).parent / f"faiss_index_semantic_p{threshold}"
    if method == "Recursive":
        return Path(__file__).parent / f"faiss_index_recursive_{size}_{overlap}"
    return Path(__file__).parent / f"faiss_index_fixed_{size}_{overlap}"


@st.cache_data(show_spinner="Chunking the articles...")
def make_solar_chunks(method, size, overlap, threshold):
    if method == "Recursive":
        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    elif method == "Fixed-size":
        splitter = CharacterTextSplitter(separator="", chunk_size=size, chunk_overlap=overlap)
    else:
        splitter = SemanticChunker(
            # OllamaEmbeddings(model="nomic-embed-text"),
            load_embeddings(),
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=threshold,
        )

    chunks = []
    for file in sorted(DATA_DIR.glob("*.txt")):
        text = file.read_text(encoding="utf-8")
        if method == "Semantic":
            sections = re.split(r"\n(?==+ )", text)
            for section in sections:
                if section.strip():
                    chunks = chunks + splitter.create_documents([section], metadatas=[{"source": file.stem}])
        else:
            chunks = chunks + splitter.create_documents([text], metadatas=[{"source": file.stem}])
    return chunks


def build_index(chunks, index_dir):
    # embeddings = NomicEmbeddings(model="nomic-embed-text")
    embeddings = load_embeddings()
    progress = st.progress(0.0, text="Embedding chunks...")
    vector_store = FAISS.from_documents(chunks[:50], embeddings)
    for i in range(50, len(chunks), 50):
        vector_store.add_documents(chunks[i:i + 50])
        done = min(i + 50, len(chunks))
        progress.progress(done / len(chunks), text=f"Embedded {done}/{len(chunks)} chunks")
    vector_store.save_local(str(index_dir))
    progress.empty()


# ---------- Load everything once ----------
# @st.cache_resource(show_spinner="Loading chunks, BM25 and the FAISS index...")
# def load_everything():
#     splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
#     chunks = []
#     for file in sorted(DATA_DIR.glob("*.txt")):
#         text = file.read_text(encoding="utf-8")
#         chunks = chunks + splitter.create_documents([text], metadatas=[{"source": file.stem}])
#
#     vector_store = FAISS.load_local(str(INDEX_DIR), NomicEmbeddings(model="nomic-embed-text"), allow_dangerous_deserialization=True)
#     bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
@st.cache_resource(show_spinner="Loading chunks, BM25 and the FAISS index...")
def load_everything(index_dir):
    # vector_store = FAISS.load_local(index_dir, NomicEmbeddings(model="nomic-embed-text"), allow_dangerous_deserialization=True)
    vector_store = FAISS.load_local(index_dir, load_embeddings(), allow_dangerous_deserialization=True)

    chunks = []
    for i in range(vector_store.index.ntotal):
        doc_id = vector_store.index_to_docstore_id[i]
        chunks.append(vector_store.docstore.search(doc_id))

    bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)

    # llm = ChatOllama(model="llama3.2", temperature=0)
    # llm = ChatOllama(model="llama3.2", temperature=0, client_kwargs={"timeout": LLM_TIMEOUT})
    llm = load_llm(LLM_TIMEOUT)
    rewrite_prompt = ChatPromptTemplate.from_messages([
        ('system', "You help search a set of encyclopedia articles about the Solar System. Rewrite the user's question as 3 different search queries that use different words, so that together they find more relevant passages."),
        ('human', "{question}")
    ])
    rewrite_chain = rewrite_prompt | llm.with_structured_output(SearchQueries)

    chunk_ids = {}
    for i, chunk in enumerate(chunks):
        chunk_ids[chunk.page_content] = i

    return chunks, chunk_ids, vector_store, bm25, rewrite_chain


@st.cache_resource(show_spinner="Loading SciFact (5,183 abstracts), BM25 and the FAISS index...")
def load_scifact():
    chunks = []
    for line in open(SCIFACT_DIR / "corpus.jsonl", encoding="utf-8"):
        row = json.loads(line)
        chunks.append(Document(
            page_content=row["title"] + ". " + row["text"],
            metadata={"source": "scifact", "doc_id": str(row["_id"]), "title": row["title"]},
        ))

    # vector_store = FAISS.load_local(str(SCIFACT_INDEX_DIR), NomicEmbeddings(model="nomic-embed-text"), allow_dangerous_deserialization=True)
    vector_store = FAISS.load_local(str(SCIFACT_INDEX_DIR), load_embeddings(), allow_dangerous_deserialization=True)
    bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)

    # llm = ChatOllama(model="llama3.2", temperature=0, client_kwargs={"timeout": LLM_TIMEOUT})
    llm = load_llm(LLM_TIMEOUT)
    rewrite_prompt = ChatPromptTemplate.from_messages([
        ('system', "You help search a collection of scientific paper abstracts. Rewrite the user's claim as 3 different search queries that use different words, so that together they find the abstracts that support or refute it."),
        ('human', "{question}")
    ])
    rewrite_chain = rewrite_prompt | llm.with_structured_output(SearchQueries)

    chunk_ids = {}
    for i, chunk in enumerate(chunks):
        chunk_ids[chunk.page_content] = i

    return chunks, chunk_ids, vector_store, bm25, rewrite_chain


@st.cache_data(show_spinner="Reading your file...")
def read_upload(file_bytes, file_name):
    if file_name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text = text + page_text + "\n"
        return text
    return file_bytes.decode("utf-8", errors="ignore")


@st.cache_resource(show_spinner="Chunking and embedding your document (about 1 minute per 100,000 characters)...")
def load_upload(text, source_name, method, size, overlap, threshold):
    if method == "Recursive":
        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    elif method == "Fixed-size":
        splitter = CharacterTextSplitter(separator="", chunk_size=size, chunk_overlap=overlap)
    else:
        splitter = SemanticChunker(
            # OllamaEmbeddings(model="nomic-embed-text"),
            load_embeddings(),
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=threshold,
        )
    chunks = splitter.create_documents([text], metadatas=[{"source": source_name}])

    # embeddings = NomicEmbeddings(model="nomic-embed-text")
    embeddings = load_embeddings()
    vector_store = FAISS.from_documents(chunks[:50], embeddings)
    for i in range(50, len(chunks), 50):
        vector_store.add_documents(chunks[i:i + 50])

    bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)

    # llm = ChatOllama(model="llama3.2", temperature=0, client_kwargs={"timeout": LLM_TIMEOUT})
    llm = load_llm(LLM_TIMEOUT)
    rewrite_prompt = ChatPromptTemplate.from_messages([
        ('system', "You help search a document that the user uploaded. Rewrite the user's question as 3 different search queries that use different words, so that together they find more relevant passages."),
        ('human', "{question}")
    ])
    rewrite_chain = rewrite_prompt | llm.with_structured_output(SearchQueries)

    chunk_ids = {}
    for i, chunk in enumerate(chunks):
        chunk_ids[chunk.page_content] = i

    return chunks, chunk_ids, vector_store, bm25, rewrite_chain


def load_scifact_questions():
    claims = {}
    for line in open(SCIFACT_DIR / "queries.jsonl", encoding="utf-8"):
        row = json.loads(line)
        claims[str(row["_id"])] = row["text"]

    relevant = {}
    for line in open(SCIFACT_DIR / "qrels_test.tsv", encoding="utf-8").readlines()[1:]:
        query_id, doc_id, score = line.strip().split("\t")
        if query_id not in relevant:
            relevant[query_id] = []
        relevant[query_id].append(doc_id)

    questions = []
    for query_id in relevant:
        questions.append({"question": claims[query_id], "type": "claim", "relevant_ids": relevant[query_id]})
    return questions


# DATASETS = ["Solar System (10 Wikipedia articles)", "SciFact benchmark (5,183 abstracts)"]
DATASETS = ["Solar System (10 Wikipedia articles)", "SciFact benchmark (5,183 abstracts)", "Your own document (upload)"]

with st.sidebar:
    dataset = st.selectbox("Dataset", DATASETS)

is_scifact = dataset == DATASETS[1]
is_upload = dataset == DATASETS[2]

uploaded = None
if is_upload:
    with st.sidebar:
        uploaded = st.file_uploader("Upload a .txt, .md or .pdf file", type=["txt", "md", "pdf"])
        st.caption(f"Only the first {MAX_UPLOAD_CHARS:,} characters are used. Your file is not saved.")

if not is_scifact:
    with st.sidebar:
        st.subheader("Chunking")
        chunk_method = st.selectbox("Chunking method", CHUNKING_METHODS)
        if chunk_method == "Semantic":
            # threshold = st.select_slider("Breakpoint percentile", [70, 80, 90, 95], value=80)
            threshold = st.select_slider("Breakpoint percentile", [70, 80, 90, 95], value=90)
            st.caption("Lower = more, smaller chunks. Each article section is split separately.")
            chunk_size = 0
            chunk_overlap = 0
            chunking_label = f"Semantic p{threshold}"
        else:
            chunk_size = st.slider("Chunk size (characters)", 200, 1600, CHUNK_SIZE, step=200)
            chunk_overlap = st.slider("Chunk overlap (characters)", 0, 300, CHUNK_OVERLAP, step=50)
            threshold = 0
            chunking_label = f"{chunk_method} {chunk_size}/{chunk_overlap}"

        built = []
        for folder in sorted(Path(__file__).parent.glob("faiss_index_*")):
            if folder.name != SCIFACT_INDEX_DIR.name:
                built.append(folder.name.replace("faiss_index_", ""))
        # st.caption("Indexes already built: " + ", ".join(built))
        if not is_upload:
            st.caption("Indexes already built: " + ", ".join(built))

# if not INDEX_DIR.exists():
#     st.error(f"No FAISS index found in {INDEX_DIR.name}. Run `python retrieval_demo.py` once first to build it.")
#     st.stop()
#
# chunks, chunk_ids, vector_store, bm25, rewrite_chain = load_everything()
if is_scifact:
    if not SCIFACT_INDEX_DIR.exists():
        st.error(f"No FAISS index found in {SCIFACT_INDEX_DIR.name}. Run `python scifact_demo.py` once first to build it.")
        st.stop()
    chunks, chunk_ids, vector_store, bm25, rewrite_chain = load_scifact()
    dataset_key = "scifact"
    chunking_label = "SciFact (whole abstracts)"
elif is_upload:
    if uploaded is None:
        st.title("Retrieval Visualizer")
        st.info("⬅️ Upload a .txt, .md or .pdf file in the sidebar. It is chunked and embedded in memory "
                "(about 1 minute per 100,000 characters), then you can search it with all 5 methods in the Search tab.")
        st.stop()
    text = read_upload(uploaded.getvalue(), uploaded.name)
    if not text.strip():
        st.title("Retrieval Visualizer")
        st.error("No text found in this file. A scanned PDF (pictures of pages) has no text to read.")
        st.stop()
    if len(text) > MAX_UPLOAD_CHARS:
        text = text[:MAX_UPLOAD_CHARS]
    chunks, chunk_ids, vector_store, bm25, rewrite_chain = load_upload(text, Path(uploaded.name).stem, chunk_method, chunk_size, chunk_overlap, threshold)
    dataset_key = "upload|" + hashlib.md5(text.encode("utf-8")).hexdigest() + "|" + chunking_label
else:
    # if not INDEX_DIR.exists():
    #     st.error(f"No FAISS index found in {INDEX_DIR.name}. Run `python retrieval_demo.py` once first to build it.")
    #     st.stop()
    # chunks, chunk_ids, vector_store, bm25, rewrite_chain = load_everything()
    index_dir = solar_index_dir(chunk_method, chunk_size, chunk_overlap, threshold)
    if not index_dir.exists():
        st.title("Retrieval Visualizer")
        st.subheader(f"No index yet for: {chunking_label}")
        # new_chunks = make_solar_chunks(chunk_method, chunk_size, chunk_overlap, threshold)
        # total_chars = 0
        # for chunk in new_chunks:
        #     total_chars = total_chars + len(chunk.page_content)
        # minutes = max(1, round(total_chars / 117000))
        # st.write(f"This setting makes **{len(new_chunks)} chunks** (average {total_chars // len(new_chunks)} characters). "
        #          f"Embedding them takes about **{minutes} minutes**. The index is saved, so this only happens once.")
        # if st.button("Build index", type="primary"):
        #     build_index(new_chunks, index_dir)
        #     st.rerun()
        # st.stop()
        if not ALLOW_BUILD:
            st.info("Building new indexes is turned off in this online demo. Pick one of the settings that is already built: "
                    + ", ".join(built))
            st.stop()
        if chunk_method == "Semantic":
            st.write("Semantic chunking first embeds every sentence to find where the topic changes, then embeds the chunks. "
                     "This takes about **25-30 minutes**. The index is saved, so this only happens once.")
            if st.button("Build index", type="primary"):
                new_chunks = make_solar_chunks(chunk_method, chunk_size, chunk_overlap, threshold)
                build_index(new_chunks, index_dir)
                st.rerun()
            st.stop()
        new_chunks = make_solar_chunks(chunk_method, chunk_size, chunk_overlap, threshold)
        total_chars = 0
        for chunk in new_chunks:
            total_chars = total_chars + len(chunk.page_content)
        minutes = max(1, round(total_chars / 117000))
        st.write(f"This setting makes **{len(new_chunks)} chunks** (average {total_chars // len(new_chunks)} characters). "
                 f"Embedding them takes about **{minutes} minutes**. The index is saved, so this only happens once.")
        if st.button("Build index", type="primary"):
            build_index(new_chunks, index_dir)
            st.rerun()
        st.stop()
    chunks, chunk_ids, vector_store, bm25, rewrite_chain = load_everything(str(index_dir))
    dataset_key = f"solar|{index_dir.name}"


# ---------- The 5 retrievers. Each returns a list of (chunk_id, score) ----------
# @st.cache_data(show_spinner=False)
def bm25_search(query, k):
    scores = bm25.vectorizer.get_scores(tokenize(query))
    best = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]
    results = []
    for i in best:
        results.append((i, float(scores[i])))
    return results


# @st.cache_data(show_spinner=False)
def vector_search(query, k):
    results = []
    for doc, distance in vector_store.similarity_search_with_score(query, k=k):
        results.append((chunk_ids[doc.page_content], float(distance)))
    return results


# @st.cache_data(show_spinner=False)
def mmr_search(query, k, lambda_mult):
    results = []
    for doc in vector_store.max_marginal_relevance_search(query, k=k, fetch_k=FETCH_K, lambda_mult=lambda_mult):
        results.append((chunk_ids[doc.page_content], None))
    return results


def hybrid_search(query, k, bm25_weight):
    scores = {}
    for rank, (chunk_id, _) in enumerate(bm25_search(query, FETCH_K)):
        scores[chunk_id] = scores.get(chunk_id, 0) + bm25_weight / (60 + rank + 1)
    for rank, (chunk_id, _) in enumerate(vector_search(query, FETCH_K)):
        scores[chunk_id] = scores.get(chunk_id, 0) + (1 - bm25_weight) / (60 + rank + 1)

    best = sorted(scores, key=scores.get, reverse=True)[:k]
    results = []
    for chunk_id in best:
        results.append((chunk_id, scores[chunk_id]))
    return results


# @st.cache_data(show_spinner="Asking llama3.2 to rewrite the question...")
# def rewrite_question(question):
#     return rewrite_chain.invoke({"question": question}).queries
@st.cache_data(show_spinner="Asking the LLM to rewrite the question...")
def rewrite_question(question, dataset):
    try:
        return rewrite_chain.invoke({"question": question}).queries
    except Exception:
        return []


def multi_query_search(query, k):
    # queries = [query] + rewrite_question(query)
    queries = [query] + rewrite_question(query, dataset)
    scores = {}
    for q in queries:
        for rank, (chunk_id, _) in enumerate(vector_search(q, k)):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank + 1)

    best = sorted(scores, key=scores.get, reverse=True)[:k]
    results = []
    for chunk_id in best:
        results.append((chunk_id, scores[chunk_id]))
    return results


def run_all(query, k, lambda_mult, bm25_weight, use_multi_query):
    results = {
        "BM25": bm25_search(query, k),
        "Vector": vector_search(query, k),
        "Hybrid": hybrid_search(query, k, bm25_weight),
        "MMR": mmr_search(query, k, lambda_mult),
    }
    if use_multi_query:
        results["Multi-query"] = multi_query_search(query, k)
    return results


def is_hit(chunk_id, test):
    chunk = chunks[chunk_id]
    if "relevant_ids" in test:
        return chunk.metadata["doc_id"] in test["relevant_ids"]
    return chunk.metadata["source"] in test["expected_sources"] and test["answer_text"].lower() in chunk.page_content.lower()


# ---------- Metrics ----------
def grade(chunk_id, test):
    if is_hit(chunk_id, test):
        return 2
    if "relevant_ids" in test:
        return 0
    if chunks[chunk_id].metadata["source"] in test["expected_sources"]:
        return 1
    return 0


# @st.cache_data(show_spinner=False)
# def all_grades(question_index):
@st.cache_data(show_spinner=False)
def all_grades(question_index, dataset):
    test = test_questions[question_index]
    grades = []
    for i in range(len(chunks)):
        grades.append(grade(i, test))
    return grades


def dcg(grades):
    total = 0
    for rank, g in enumerate(grades, start=1):
        total = total + (2 ** g - 1) / math.log2(rank + 1)
    return total


def calculate_metrics(result_ids, question_index, k):
    test = test_questions[question_index]
    grades = []
    for chunk_id in result_ids:
        grades.append(grade(chunk_id, test))

    # corpus_grades = all_grades(question_index)
    # corpus_grades = all_grades(question_index, dataset)
    corpus_grades = all_grades(question_index, dataset_key)
    total_correct = corpus_grades.count(2)

    correct_found = grades.count(2)
    hit = 1 if correct_found > 0 else 0
    precision = correct_found / k
    recall = correct_found / total_correct if total_correct > 0 else 0

    first_rank = None
    for rank, g in enumerate(grades, start=1):
        if g == 2:
            first_rank = rank
            break
    reciprocal_rank = 1 / first_rank if first_rank else 0

    precision_sum = 0
    correct_so_far = 0
    for rank, g in enumerate(grades, start=1):
        if g == 2:
            correct_so_far = correct_so_far + 1
            precision_sum = precision_sum + correct_so_far / rank
    average_precision = precision_sum / min(total_correct, k) if total_correct > 0 else 0

    ideal = sorted(corpus_grades, reverse=True)[:k]
    ndcg = dcg(grades) / dcg(ideal) if dcg(ideal) > 0 else 0

    return {
        "Hit": hit,
        "Precision": precision,
        "Recall": recall,
        "RR": reciprocal_rank,
        "AP": average_precision,
        "nDCG": ndcg,
        "first_rank": first_rank,
        "total_correct": total_correct,
    }


class Relevance(BaseModel):
    relevant: bool


@st.cache_resource
def load_judge():
    # llm = ChatOllama(model="llama3.2", temperature=0)
    # llm = ChatOllama(model="llama3.2", temperature=0, client_kwargs={"timeout": LLM_TIMEOUT})
    llm = load_llm(LLM_TIMEOUT)
    judge_prompt = ChatPromptTemplate.from_messages([
        ('system', "You judge search results. Say relevant=true only if the passage contains information that answers the question or directly helps to answer it. Otherwise say relevant=false."),
        ('human', "Question: {question}\n\nPassage:\n{passage}")
    ])
    return judge_prompt | llm.with_structured_output(Relevance)


# @st.cache_data(show_spinner=False)
# def llm_judge(question, chunk_id):
#     judge_chain = load_judge()
#     return judge_chain.invoke({"question": question, "passage": chunks[chunk_id].page_content}).relevant
@st.cache_data(show_spinner=False)
def llm_judge(question, chunk_id, dataset):
    judge_chain = load_judge()
    try:
        return judge_chain.invoke({"question": question, "passage": chunks[chunk_id].page_content}).relevant
    except Exception:
        return False


def llm_metrics(question, result_ids):
    judgements = []
    for chunk_id in result_ids:
        # judgements.append(llm_judge(question, chunk_id))
        # judgements.append(llm_judge(question, chunk_id, dataset))
        judgements.append(llm_judge(question, chunk_id, dataset_key))

    relevance = judgements.count(True) / len(judgements)

    precision_sum = 0
    relevant_so_far = 0
    for rank, relevant in enumerate(judgements, start=1):
        if relevant:
            relevant_so_far = relevant_so_far + 1
            precision_sum = precision_sum + relevant_so_far / rank
    context_precision = precision_sum / relevant_so_far if relevant_so_far > 0 else 0

    return {"LLM relevance": relevance, "LLM context precision": context_precision}


# ---------- Answer generation ----------
@st.cache_resource
def load_answer_chains():
    # llm = ChatOllama(model="llama3.2", temperature=0, client_kwargs={"timeout": LLM_TIMEOUT})
    # llm = ChatOllama(model="llama3.2", temperature=0, client_kwargs={"timeout": ANSWER_TIMEOUT})
    llm = load_llm(ANSWER_TIMEOUT)
    solar_prompt = ChatPromptTemplate.from_messages([
        # ('system', "You answer questions about the Solar System using only the numbered passages you are given. "
        ('system', "You answer questions using only the numbered passages you are given. "
                   # "If the passages do not contain the answer, reply exactly: I don't know based on these passages. "
                   "The answer may need information from several passages: combine them and explain the link. "
                   "Only if no passage is relevant, reply exactly: I don't know based on these passages. "
                   "Answer in 2-3 sentences and say which passage numbers you used, like [2]."),
        ('human', "Passages:\n{context}\n\nQuestion: {question}")
    ])
    scifact_prompt = ChatPromptTemplate.from_messages([
        ('system', "You check scientific claims using only the numbered abstracts you are given. "
                   "Start your reply with one of: SUPPORTED, REFUTED or NOT ENOUGH INFO. "
                   "Then explain in 2-3 sentences and say which abstract numbers you used, like [2]."),
        ('human', "Abstracts:\n{context}\n\nClaim: {question}")
    ])
    return solar_prompt | llm | StrOutputParser(), scifact_prompt | llm | StrOutputParser()


@st.cache_data(show_spinner=False)
def generate_answer(question, result_ids, dataset_key):
    solar_chain, scifact_chain = load_answer_chains()

    context = ""
    for n, chunk_id in enumerate(result_ids, start=1):
        chunk = chunks[chunk_id]
        if "doc_id" in chunk.metadata:
            label = f"paper {chunk.metadata['doc_id']}"
        else:
            label = chunk.metadata["source"]
        context = context + f"[{n}] ({label}) {chunk.page_content}\n\n"

    if dataset_key == "scifact":
        chain = scifact_chain
    else:
        chain = solar_chain
    try:
        answer = chain.invoke({"context": context, "question": question})
        # some models write non-breaking spaces, which would break the answer_text match
        return answer.replace("\u202f", " ").replace("\xa0", " ")
    except Exception:
        # return "(llama3.2 did not answer within the time limit)"
        return "(The LLM did not answer. The free Groq limit may be used up for now: try again in a minute.)"


def answer_is_correct(answer, test):
    # return test["answer_text"].lower() in answer.lower()
    if "don't know" in answer.lower():
        return False
    return test["answer_text"].lower() in answer.lower()


def run_all_timed(query, k, lambda_mult, bm25_weight, use_multi_query):
    results = {}
    times = {}

    start = time.perf_counter()
    results["BM25"] = bm25_search(query, k)
    times["BM25"] = time.perf_counter() - start

    start = time.perf_counter()
    results["Vector"] = vector_search(query, k)
    times["Vector"] = time.perf_counter() - start

    start = time.perf_counter()
    results["Hybrid"] = hybrid_search(query, k, bm25_weight)
    times["Hybrid"] = time.perf_counter() - start

    start = time.perf_counter()
    results["MMR"] = mmr_search(query, k, lambda_mult)
    times["MMR"] = time.perf_counter() - start

    if use_multi_query:
        start = time.perf_counter()
        results["Multi-query"] = multi_query_search(query, k)
        times["Multi-query"] = time.perf_counter() - start

    return results, times


# ---------- Drawing ----------
def highlight(text, query):
    safe = html.escape(text)
    for word in set(tokenize(query)):
        if word in STOP_WORDS or len(word) < 3:
            continue
        safe = re.sub(rf"(?i)\b({re.escape(word)}\w*)", r'<mark style="background:#ffe066;color:#000;padding:0 1px;">\1</mark>', safe)
    return safe


def score_text(method, score):
    if score is None:
        return "no score (MMR re-orders by variety)"
    if method == "BM25":
        return f"BM25 score {score:.2f} (higher = better)"
    if method == "Vector":
        return f"distance {score:.3f} (lower = closer)"
    return f"fusion score {score:.4f} (higher = better)"


def render_card(rank, method, chunk_id, score, query, found_by, test):
    chunk = chunks[chunk_id]
    source = chunk.metadata["source"]
    color = PLANET_COLORS.get(source, "#495057")
    if "doc_id" in chunk.metadata:
        source = f"paper {chunk.metadata['doc_id']}"

    border = "1px solid rgba(128,128,128,0.35)"
    tick = ""
    if test is not None and is_hit(chunk_id, test):
        border = "2px solid #2f9e44"
        tick = '<span style="color:#2f9e44;font-weight:700;"> ✓ answer</span>'

    return (
        f'<div style="border:{border};border-radius:8px;padding:8px;margin-bottom:10px;font-size:0.82rem;line-height:1.5;">'
        f'<div style="margin-bottom:4px;"><b>#{rank}</b> '
        f'<span style="background:{color};color:#fff;border-radius:10px;padding:1px 8px;font-size:0.75rem;">{source}</span>'
        f'{tick}</div>'
        f'<div style="opacity:0.7;font-size:0.72rem;">{score_text(method, score)} · chunk {chunk_id} · found by {found_by}/{len(METHODS_SHOWN)}</div>'
        f'<div style="margin-top:6px;max-height:220px;overflow-y:auto;white-space:pre-wrap;">{highlight(chunk.page_content, query)}</div>'
        f'</div>'
    )


# ---------- Page ----------
st.set_page_config(page_title="Retrieval Visualizer", layout="wide")
st.title("Retrieval Visualizer")
# st.caption(f"10 Wikipedia articles about the Solar System → {len(chunks)} chunks of {CHUNK_SIZE} characters · embeddings: nomic-embed-text · vector store: FAISS")
#
# test_questions = json.loads((DATA_DIR / "test_questions.json").read_text(encoding="utf-8"))
if is_scifact:
    st.caption(f"BEIR SciFact: {len(chunks)} scientific abstracts (one document each) · 300 test claims with expert relevance labels · embeddings: nomic-embed-text · vector store: FAISS")
    test_questions = load_scifact_questions()
elif is_upload:
    st.caption(f"Your document \"{uploaded.name}\" ({len(text):,} characters) → {len(chunks)} chunks ({chunking_label}) · embeddings: nomic-embed-text · vector store: FAISS (in memory)")
    test_questions = []
else:
    # st.caption(f"10 Wikipedia articles about the Solar System → {len(chunks)} chunks of {CHUNK_SIZE} characters · embeddings: nomic-embed-text · vector store: FAISS")
    st.caption(f"10 Wikipedia articles about the Solar System → {len(chunks)} chunks ({chunking_label}) · embeddings: nomic-embed-text · vector store: FAISS")
    test_questions = json.loads((DATA_DIR / "test_questions.json").read_text(encoding="utf-8"))

with st.expander("👋 How to use this app", expanded=True):
    st.markdown("""
Before an AI chatbot can answer from documents (RAG), it first has to **find the right passages**. That step is called **retrieval**.
This app runs **5 retrieval methods** on the same question, so you can see what each one finds and which works best.

| Method | How it finds passages |
|---|---|
| **BM25** | Matches the exact words of the question (keyword search) |
| **Vector** | Matches the *meaning*, even with different words (embeddings) |
| **Hybrid** | Combines BM25 and Vector |
| **MMR** | Like Vector, but avoids returning near-duplicate passages |
| **Multi-query** | An LLM rewrites the question 3 ways and searches with all of them (tick it in the sidebar) |

**Try it in 3 steps**
1. **Pick a dataset** in the sidebar: the Solar System (Wikipedia), SciFact (a real research benchmark), or **upload your own document**.
2. **🔍 Search tab:** pick a test question or type your own. Each column is one method. A **green border** means the passage really contains the answer.
   Tick **✍️ Generate an answer** to see the answer an LLM writes from each method's passages.
3. **📊 Test set scores tab:** click **Run test set** to score every method on all the test questions at once.
   Then change the chunking or a setting in the sidebar, run it again, and compare the runs in the table at the bottom.

**Good first test:** on the Solar System, compare a *keyword* question with a *paraphrase* question. BM25 wins on exact names, Vector wins when the words differ.
""")

with st.sidebar:
    st.header("Settings")
    # top_k = st.slider("Top K (results per method)", 1, 10, 4)
    if is_scifact:
        top_k = st.slider("Top K (results per method)", 1, 20, 10, key="k_scifact")
    else:
        top_k = st.slider("Top K (results per method)", 1, 10, 4, key="k_solar")
    st.subheader("Hybrid")
    bm25_weight = st.slider("BM25 weight", 0.0, 1.0, 0.5, step=0.1)
    st.caption(f"Vector weight = {1 - bm25_weight:.1f}. 1.0 = pure BM25, 0.0 = pure vector.")
    st.subheader("MMR")
    lambda_mult = st.slider("Relevance vs variety (lambda)", 0.0, 1.0, 0.5, step=0.1)
    st.caption("1.0 = same as plain vector search. Lower = more variety, less relevance.")
    st.subheader("Multi-query")
    # use_multi_query = st.checkbox("Use multi-query (calls llama3.2, slower)", value=True)
    # use_multi_query = st.checkbox("Use multi-query (calls llama3.2, slower)", value=False)
    use_multi_query = st.checkbox("Use multi-query (calls the LLM, slower)", value=False)
    st.caption(f"LLM: {GROQ_MODEL} on Groq")

if use_multi_query:
    METHODS_SHOWN = METHODS
else:
    METHODS_SHOWN = METHODS[:4]

search_tab, test_tab = st.tabs(["🔍 Search", "📊 Test set scores"])

# ---------- Tab 2: run every test question and calculate the metrics ----------
with test_tab:
    if is_upload:
        st.info("Test scores need questions with known correct answers, so they are only available for the Solar System "
                "and SciFact datasets. Use the 🔍 Search tab to explore your document.")
    else:
        # st.write(f"Runs all {len(test_questions)} questions in `test_questions.json` with the current sidebar settings (K = {top_k}).")
        if is_scifact:
            num_questions = st.slider("Number of test claims", 10, len(test_questions), 50, step=10)
            st.write(f"Runs the first {num_questions} of the {len(test_questions)} SciFact test claims with the current sidebar settings (K = {top_k}). "
                     f"Multi-query adds one LLM call per claim, about 1 second each.")
            st.caption("Published reference (BEIR paper): BM25 nDCG@10 ≈ 0.665 on SciFact.")
        else:
            # num_questions = len(test_questions)
            # st.write(f"Runs all {len(test_questions)} questions in `test_questions.json` with the current sidebar settings (K = {top_k}).")
            num_questions = st.slider("Number of test questions", 1, len(test_questions), len(test_questions))
            st.write(f"Runs the first {num_questions} of the {len(test_questions)} questions in `test_questions.json` with the current sidebar settings (K = {top_k}).")
        run_questions = test_questions[:num_questions]
        # use_llm_judge = st.checkbox("Also run the LLM judge (RAGAS-style). Slow: llama3.2 reads every retrieved chunk, a few minutes the first time.")
        use_llm_judge = st.checkbox("Also run the LLM judge (RAGAS-style). The LLM reads every retrieved chunk and says if it is relevant.")
        use_answers = False
        if not is_scifact:
            # use_answers = st.checkbox("Also generate answers (end-to-end). llama3.2 answers every question from each method's chunks; "
            #                           "an answer counts as correct if it mentions the answer text. About 5 minutes the first time.")
            # use_answers = st.checkbox("Also generate answers (end-to-end). llama3.2 answers every question from each method's chunks; "
            #                           "an answer counts as correct if it mentions the answer text. Very slow on CPU: about 20-30 seconds per answer, "
            #                           "so 17 questions × 5 methods takes 40-50 minutes the first time (cached after that).")
            use_answers = st.checkbox("Also generate answers (end-to-end). The LLM answers every question from each method's chunks; "
                                      "an answer counts as correct if it mentions the answer text.")

        llm_seconds = 0
        if use_llm_judge:
            llm_seconds = llm_seconds + len(run_questions) * len(METHODS_SHOWN) * top_k * JUDGE_SECONDS
        if use_answers:
            llm_seconds = llm_seconds + len(run_questions) * len(METHODS_SHOWN) * ANSWER_SECONDS
        if llm_seconds > 0:
            st.warning(f"⏱️ With these options the run takes about **{max(1, round(llm_seconds / 60))} minutes** the first time "
                       f"({len(run_questions)} questions × {len(METHODS_SHOWN)} methods). Lower the number of questions above for a quicker run.")

        with st.expander("What do the metrics mean?"):
            if is_scifact:
                st.markdown("For SciFact, a document is **correct** if the experts labelled it as relevant to the claim (from `qrels_test.tsv`). There is no partly relevant grade.")
            else:
                st.markdown("A chunk is **correct** if it comes from the expected article **and** contains the answer text. "
                            "For nDCG, a chunk from the expected article without the answer text counts as **partly relevant**.")
            st.markdown(f"""

| Metric | Question it answers | Example (correct chunks at ranks 2 and 4) |
|---|---|---|
| **Hit rate@K** | Did at least one correct chunk appear in the top K? | 1 |
| **Precision@K** | What fraction of the top K is correct? | 2/4 = 0.5 |
| **Recall@K** | What fraction of *all* correct chunks in the corpus was found? | 2 of 10 in corpus = 0.2 |
| **MRR** | How high is the first correct chunk? (1/rank) | 1/2 = 0.5 |
| **MAP@K** | Average precision at every position where a correct chunk appears | (1/2 + 2/4) / 2 = 0.5 |
| **nDCG@K** | Like MAP but with graded relevance (2 = correct, 1 = right article) and less credit lower down. 1.0 = perfect order | |
| **LLM relevance** | Fraction of the top K that the LLM says helps answer the question | |
| **LLM context precision** | Like MAP, but using the LLM's judgement instead of the answer text (this is how RAGAS does it) | |
| **Answer accuracy** | Fraction of questions where the LLM's answer, written only from that method's chunks, mentions the answer text | |
| **Latency** | Average time per question. Multi-query includes the LLM call | |

Every metric except latency is averaged over all questions. Recall is low for broad questions because words like "water" appear in very many chunks.
""")

        if st.button("Run test set", type="primary"):
            # bm25_search.clear()
            # vector_search.clear()
            # mmr_search.clear()
            rewrite_question.clear()

            all_metrics = {}
            for method in METHODS_SHOWN:
                all_metrics[method] = []

            question_rows = []
            progress = st.progress(0.0, text="Running...")
            # for n, q in enumerate(test_questions):
            for n, q in enumerate(run_questions):
                results, times = run_all_timed(q["question"], top_k, lambda_mult, bm25_weight, use_multi_query)
                # row = {"type": q["type"], "question": q["question"], "correct chunks in corpus": all_grades(n).count(2)}
                # row = {"type": q["type"], "question": q["question"], "correct chunks in corpus": all_grades(n, dataset).count(2)}
                row = {"type": q["type"], "question": q["question"], "correct chunks in corpus": all_grades(n, dataset_key).count(2)}

                for method in results:
                    result_ids = []
                    for chunk_id, _ in results[method]:
                        result_ids.append(chunk_id)

                    metrics = calculate_metrics(result_ids, n, top_k)
                    if use_llm_judge:
                        progress.progress(n / len(test_questions), text=f"Question {n + 1}: LLM judging {method} results...")
                        metrics.update(llm_metrics(q["question"], result_ids))
                    if use_answers:
                        progress.progress(n / len(run_questions), text=f"Question {n + 1}: {method} is writing an answer...")
                        answer = generate_answer(q["question"], result_ids, dataset_key)
                        if answer_is_correct(answer, q):
                            metrics["Answer correct"] = 1
                        else:
                            metrics["Answer correct"] = 0
                    metrics["Latency"] = times[method] * 1000
                    all_metrics[method].append(metrics)

                    if metrics["first_rank"]:
                        cell = f"✓ #{metrics['first_rank']}"
                    else:
                        cell = "✗"
                    if q["type"] in ["broad", "vague"]:
                        found = set()
                        for chunk_id in result_ids:
                            if chunks[chunk_id].metadata["source"] in q["expected_sources"]:
                                found.add(chunks[chunk_id].metadata["source"])
                        cell = cell + f"  {len(found)}/{len(q['expected_sources'])} articles"
                    row[method] = cell

                question_rows.append(row)
                # progress.progress((n + 1) / len(test_questions), text=f"Question {n + 1}/{len(test_questions)}")
                progress.progress((n + 1) / len(run_questions), text=f"Question {n + 1}/{len(run_questions)}")
            progress.empty()

            metric_names = {
                "Hit": f"Hit rate@{top_k}",
                "Precision": f"Precision@{top_k}",
                "Recall": f"Recall@{top_k}",
                "RR": "MRR",
                "AP": f"MAP@{top_k}",
                "nDCG": f"nDCG@{top_k}",
            }
            if use_llm_judge:
                metric_names["LLM relevance"] = "LLM relevance"
                metric_names["LLM context precision"] = "LLM context precision"
            if use_answers:
                metric_names["Answer correct"] = "Answer accuracy"

            summary_rows = []
            for method in all_metrics:
                summary_row = {"method": method}
                for key, label in metric_names.items():
                    total = 0
                    for metrics in all_metrics[method]:
                        total = total + metrics[key]
                    summary_row[label] = total / len(all_metrics[method])
                total_time = 0
                for metrics in all_metrics[method]:
                    total_time = total_time + metrics["Latency"]
                summary_row["Avg latency (ms)"] = round(total_time / len(all_metrics[method]))
                summary_rows.append(summary_row)

            column_config = {}
            for label in metric_names.values():
                column_config[label] = st.column_config.ProgressColumn(label, min_value=0, max_value=1, format="%.2f")

            st.subheader("Summary (averaged over all questions)")
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True, column_config=column_config)

            if "run_history" not in st.session_state:
                st.session_state["run_history"] = []
                st.session_state["run_count"] = 0
            st.session_state["run_count"] = st.session_state["run_count"] + 1
            for summary_row in summary_rows:
                history_row = {"run": st.session_state["run_count"], "chunking": chunking_label, "chunks": len(chunks), "K": top_k, "questions": len(run_questions)}
                for key in summary_row:
                    history_row[key] = summary_row[key]
                st.session_state["run_history"].append(history_row)

            st.subheader("Hit rate per question type")
            type_rows = []
            types = []
            # for q in test_questions:
            for q in run_questions:
                if q["type"] not in types:
                    types.append(q["type"])
            for method in all_metrics:
                type_row = {"method": method}
                for t in types:
                    hits = 0
                    count = 0
                    # for n, q in enumerate(test_questions):
                    for n, q in enumerate(run_questions):
                        if q["type"] == t:
                            count = count + 1
                            hits = hits + all_metrics[method][n]["Hit"]
                    type_row[f"{t} ({count})"] = f"{hits}/{count}"
                type_rows.append(type_row)
            st.dataframe(pd.DataFrame(type_rows), hide_index=True, use_container_width=True)

            st.subheader("Per question")
            st.caption("✓ #2 = the first correct chunk was at rank 2. ✗ = no correct chunk in the top K.")
            st.dataframe(pd.DataFrame(question_rows), hide_index=True, use_container_width=True)

        if "run_history" in st.session_state:
            st.divider()
            st.subheader("All test runs this session")
            st.caption("Change the chunking (or any other setting) in the sidebar, run the test set again, and compare the runs here. "
                       "The list is cleared when you refresh the page.")
            history_table = pd.DataFrame(st.session_state["run_history"])
            history_config = {}
            for column_name in history_table.columns:
                if column_name.startswith(("Hit", "Precision", "Recall", "MRR", "MAP", "nDCG", "LLM", "Answer")):
                    history_config[column_name] = st.column_config.NumberColumn(column_name, format="%.3f")
            st.dataframe(history_table, hide_index=True, use_container_width=True, column_config=history_config)

# ---------- Tab 1: one query, side by side ----------
with search_tab:
    options = ["✏️ Type your own question"]
    for q in test_questions:
        options.append(f"[{q['type']}] {q['question']}")
    choice = st.selectbox("Pick a test question or type your own", options)

    test = None
    if choice == options[0]:
        # query = st.text_input("Your question", placeholder="e.g. Which planet has the tallest volcano?")
        if is_upload:
            query = st.text_input("Your question", placeholder="Ask something about your document")
        else:
            query = st.text_input("Your question", placeholder="e.g. Which planet has the tallest volcano?")
    else:
        test = test_questions[options.index(choice) - 1]
        query = test["question"]
        # st.info(f"Expected article: **{', '.join(test['expected_sources'])}** · a correct chunk contains \"{test['answer_text']}\". Correct chunks get a green border.")
        if is_scifact:
            st.info(f"Correct paper(s) according to the experts: **{', '.join(test['relevant_ids'])}**. Correct papers get a green border.")
        else:
            st.info(f"Expected article: **{', '.join(test['expected_sources'])}** · a correct chunk contains \"{test['answer_text']}\". Correct chunks get a green border.")

    # generate_answers = st.checkbox("✍️ Generate an answer from each method's chunks (llama3.2 answers using only those chunks, about 5-10 seconds per method)")
    # generate_answers = st.checkbox("✍️ Generate an answer from each method's chunks (llama3.2 answers using only those chunks, "
    #                                "about 20-30 seconds per method on CPU, so 2-3 minutes per question the first time)")
    generate_answers = st.checkbox("✍️ Generate an answer from each method's chunks (the LLM answers using only those chunks)")

    if not query.strip():
        st.stop()

    results = run_all(query, top_k, lambda_mult, bm25_weight, use_multi_query)

    if use_multi_query:
        with st.expander("Queries written by the LLM for multi-query"):
            # for q in rewrite_question(query):
            for q in rewrite_question(query, dataset):
                st.write("•", q)

    found_by = {}
    for method in results:
        for chunk_id, _ in results[method]:
            found_by[chunk_id] = found_by.get(chunk_id, 0) + 1

    columns = st.columns(len(results))
    for column, method in zip(columns, results):
        with column:
            st.subheader(method)
            hits = 0
            sources = set()
            for chunk_id, _ in results[method]:
                sources.add(chunks[chunk_id].metadata["source"])
                if test is not None and is_hit(chunk_id, test):
                    hits = hits + 1
            a, b = st.columns(2)
            # a.metric("Articles", len(sources))
            # if not is_scifact:
            if not is_scifact and not is_upload:
                a.metric("Articles", len(sources))
            if test is not None:
                b.metric("Correct", f"{hits}/{len(results[method])}")

            if generate_answers:
                result_ids = []
                for chunk_id, _ in results[method]:
                    result_ids.append(chunk_id)
                with st.spinner(f"{method}: writing answer..."):
                    answer = generate_answer(query, result_ids, dataset_key)

                verdict = ""
                if test is not None and not is_scifact:
                    if answer_is_correct(answer, test):
                        verdict = f'<div style="color:#2f9e44;font-weight:700;margin-bottom:4px;">✓ mentions "{html.escape(test["answer_text"])}"</div>'
                    elif "don't know" in answer.lower():
                        verdict = '<div style="color:#e8590c;font-weight:700;margin-bottom:4px;">🤷 said it doesn\'t know</div>'
                    else:
                        verdict = f'<div style="color:#e03131;font-weight:700;margin-bottom:4px;">✗ does not mention "{html.escape(test["answer_text"])}"</div>'
                st.html(
                    '<div style="border:2px solid #4c6ef5;border-radius:8px;padding:8px;margin-bottom:12px;font-size:0.85rem;line-height:1.5;">'
                    '<div style="font-weight:700;margin-bottom:4px;">✍️ Answer</div>'
                    f'{verdict}<div style="white-space:pre-wrap;">{html.escape(answer)}</div></div>'
                )

            cards = ""
            for rank, (chunk_id, score) in enumerate(results[method], start=1):
                cards = cards + render_card(rank, method, chunk_id, score, query, found_by[chunk_id], test)
            st.html(cards)

    st.subheader("Which method found which chunk?")
    st.caption("Each row is one chunk. The number is its rank in that method's results.")
    rows = []
    for chunk_id in sorted(found_by, key=found_by.get, reverse=True):
        chunk = chunks[chunk_id]
        # row = {"chunk": f"{chunk.metadata['source']} #{chunk_id}: {chunk.page_content[:70]}..."}
        if is_scifact:
            row = {"chunk": f"paper {chunk.metadata['doc_id']}: {chunk.page_content[:70]}..."}
        else:
            row = {"chunk": f"{chunk.metadata['source']} #{chunk_id}: {chunk.page_content[:70]}..."}
        for method in results:
            row[method] = ""
            for rank, (cid, _) in enumerate(results[method], start=1):
                if cid == chunk_id:
                    # row[method] = rank
                    row[method] = str(rank)
        row["found by"] = found_by[chunk_id]
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# # ---------- Tab 2: run every test question ----------
# with test_tab:
#     st.write(f"Runs all {len(test_questions)} questions in `test_questions.json` with the current sidebar settings.")
#     st.caption("A ✓ means at least one of the top K chunks comes from the expected article and contains the answer text. "
#                "For broad and vague questions, the number shows how many of the expected articles were found.")
#
#     if st.button("Run test set", type="primary"):
#         table = []
#         totals = {}
#         for method in METHODS_SHOWN:
#             totals[method] = 0
#
#         progress = st.progress(0.0, text="Running...")
#         for n, q in enumerate(test_questions):
#             results = run_all(q["question"], top_k, lambda_mult, bm25_weight, use_multi_query)
#             row = {"type": q["type"], "question": q["question"]}
#             for method in results:
#                 hit = False
#                 found = set()
#                 for chunk_id, _ in results[method]:
#                     if chunks[chunk_id].metadata["source"] in q["expected_sources"]:
#                         found.add(chunks[chunk_id].metadata["source"])
#                     if is_hit(chunk_id, q):
#                         hit = True
#                 if hit:
#                     totals[method] = totals[method] + 1
#                 if q["type"] in ["broad", "vague"]:
#                     row[method] = f"{'✓' if hit else '✗'} {len(found)}/{len(q['expected_sources'])}"
#                 else:
#                     row[method] = "✓" if hit else "✗"
#             table.append(row)
#             progress.progress((n + 1) / len(test_questions), text=f"Question {n + 1}/{len(test_questions)}")
#         progress.empty()
#
#         score_columns = st.columns(len(totals))
#         for column, method in zip(score_columns, totals):
#             column.metric(method, f"{totals[method]}/{len(test_questions)}")
#
#         st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
