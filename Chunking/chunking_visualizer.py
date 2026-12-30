import html
from pathlib import Path

import pandas as pd
import streamlit as st

from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
# from langchain_ollama import OllamaEmbeddings
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding


DATA_FILE = Path(__file__).parent / "data" / "photosynthesis.txt"
EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5-Q"
EMBED_CACHE = Path(__file__).parent.parent / ".fastembed_cache"


class FastNomicEmbeddings(Embeddings):
    def __init__(self):
        self.model = TextEmbedding(model_name=EMBED_MODEL, cache_dir=str(EMBED_CACHE))

    def embed_documents(self, texts):
        vectors = []
        for vector in self.model.embed(texts):
            vectors.append(vector.tolist())
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embeddings():
    return FastNomicEmbeddings()

COLORS = [
    "rgba(255, 99, 132, 0.28)",
    "rgba(54, 162, 235, 0.28)",
    "rgba(255, 206, 86, 0.35)",
    "rgba(75, 192, 192, 0.30)",
    "rgba(153, 102, 255, 0.28)",
    "rgba(255, 159, 64, 0.30)",
]


@st.cache_data
def load_article():
    return DATA_FILE.read_text(encoding="utf-8")


def get_excerpt(article, start_marker, end_marker):
    start = article.index(start_marker)
    end = article.index(end_marker, start + 1) if end_marker else len(article)
    return article[start:end].strip()


# @st.cache_data(show_spinner="Embedding sentences for semantic chunking...")
# def semantic_chunks(text, threshold):
#     splitter = SemanticChunker(
#         OllamaEmbeddings(model="nomic-embed-text"),
#         breakpoint_threshold_type="percentile",
#         breakpoint_threshold_amount=threshold,
#     )
#     return splitter.split_text(text)
@st.cache_data(show_spinner="Embedding sentences for semantic chunking...")
def semantic_chunks(text, threshold_type, amount):
    splitter = SemanticChunker(
        # OllamaEmbeddings(model="nomic-embed-text"),
        load_embeddings(),
        breakpoint_threshold_type=threshold_type,
        breakpoint_threshold_amount=amount,
    )
    chunks = splitter.split_text(text)

    sentences = splitter._get_single_sentences_list(text)
    if len(sentences) < 2:
        return chunks, None, None
    distances, _ = splitter._calculate_sentence_distances(sentences)
    threshold, _ = splitter._calculate_breakpoint_threshold(distances)
    return chunks, threshold, max(distances)


SEMANTIC_TYPES = {
    "percentile": (50.0, 99.0, 80.0, 1.0, "Cuts at the largest X% of gaps between sentences. Lower = more chunks."),
    "standard_deviation": (0.25, 3.0, 1.0, 0.25, "Cuts where a gap is more than X standard deviations above the average gap. Lower = more chunks."),
    "interquartile": (0.25, 3.0, 0.5, 0.25, "Cuts where a gap is unusually large compared with the middle half of all gaps. Lower = more chunks."),
    "gradient": (50.0, 99.0, 80.0, 1.0, "Cuts where the gaps rise sharply. Meant for text where all sentences are closely related."),
}


# def cuts_mid_word(prev_chunk, next_chunk):
#     return prev_chunk[-1:].isalnum() and next_chunk[:1].isalnum()
def find_mid_word_cuts(text, chunks):
    cuts = set()
    pos = 0
    for i, chunk in enumerate(chunks):
        start = text.find(chunk[:40], pos)
        if start == -1:
            continue
        if i > 0 and start > 0 and text[start - 1].isalnum() and text[start].isalnum():
            cuts.add(i)
        pos = start + 1
    return cuts


def render_chunks(chunks, cuts):
    parts = []
    for i, chunk in enumerate(chunks):
        color = COLORS[i % len(COLORS)]
        # if i > 0 and cuts_mid_word(chunks[i - 1], chunk):
        if i in cuts:
            parts.append('<span title="Cut in the middle of a word" style="color:#e03131;font-weight:700;">✂</span>')
        parts.append(
            f'<span style="background:{color};border-radius:4px;padding:1px 2px;">'
            f'<sup style="font-weight:700;opacity:0.8;">#{i + 1}</sup> {html.escape(chunk)}</span>'
        )
    return '<div style="white-space:pre-wrap;line-height:1.7;font-size:0.9rem;">' + "".join(parts) + "</div>"


st.set_page_config(page_title="Chunking Visualizer", layout="wide")
st.title("Chunking Visualizer")
st.caption("Source: Wikipedia, \"Photosynthesis\" (CC BY-SA). Each colour is one chunk. ✂ marks a cut in the middle of a word.")

article = load_article()

EXCERPTS = {
    "Water photolysis → Calvin cycle": ("=== Water photolysis ===", "=== Carbon concentrating mechanisms ==="),
    "Introduction": ("Photosynthesis is a system", "== Overview =="),
    "Overview": ("== Overview ==", "== Photosynthetic membranes and organelles =="),
}

with st.sidebar:
    st.header("Settings")
    excerpt_name = st.selectbox("Excerpt", list(EXCERPTS.keys()) + ["Paste your own text"])
    chunk_size = st.slider("Chunk size (characters)", 100, 1500, 600, step=50)
    chunk_overlap = st.slider("Chunk overlap (characters)", 0, 300, 0, step=25)
    # threshold = st.slider("Semantic breakpoint percentile", 50, 99, 80)
    # st.caption("Lower percentile = more, smaller semantic chunks.")
    st.subheader("Semantic")
    threshold_type = st.selectbox("Threshold type", list(SEMANTIC_TYPES.keys()))
    low, high, default, step, help_text = SEMANTIC_TYPES[threshold_type]
    amount = st.slider("Threshold amount", low, high, default, step=step, key=f"amount_{threshold_type}")
    st.caption(help_text)

if excerpt_name == "Paste your own text":
    text = st.text_area("Your text", height=200)
    if not text.strip():
        st.info("Paste some text to chunk.")
        st.stop()
else:
    text = get_excerpt(article, *EXCERPTS[excerpt_name])

if chunk_overlap >= chunk_size:
    st.error("Overlap must be smaller than the chunk size.")
    st.stop()

with st.expander(f"Original text ({len(text)} characters)"):
    st.text(text)

fixed = CharacterTextSplitter(separator="", chunk_size=chunk_size, chunk_overlap=chunk_overlap).split_text(text)
recursive = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap).split_text(text)
# semantic = semantic_chunks(text, threshold)
semantic, semantic_threshold, largest_gap = semantic_chunks(text, threshold_type, amount)

# methods = {
#     "1. Fixed-size": fixed,
#     "2. Recursive": recursive,
#     "3. Semantic": semantic,
# }
methods = {
    "1. Fixed-size": fixed,
    "2. Recursive": recursive,
    f"3. Semantic ({threshold_type})": semantic,
}

columns = st.columns(3)
for column, (name, chunks) in zip(columns, methods.items()):
    with column:
        st.subheader(name)
        sizes = [len(c) for c in chunks]
        # mid_word_cuts = sum(cuts_mid_word(chunks[i - 1], chunks[i]) for i in range(1, len(chunks)))
        cuts = find_mid_word_cuts(text, chunks)
        a, b, c = st.columns(3)
        a.metric("Chunks", len(chunks))
        b.metric("Avg size", round(sum(sizes) / len(sizes)))
        # c.metric("✂ cuts", mid_word_cuts)
        c.metric("✂ cuts", len(cuts))
        if name.startswith("3.") and semantic_threshold is not None and threshold_type == "gradient":
            st.caption(f"Threshold calculated: {semantic_threshold:.3f} (applied to the change in gaps, not the gaps themselves)")
        elif name.startswith("3.") and semantic_threshold is not None:
            st.caption(f"Threshold calculated: {semantic_threshold:.3f} · Largest gap in text: {largest_gap:.3f}")
            if semantic_threshold > largest_gap:
                st.warning("The threshold is higher than every gap, so no cuts were made. Lower the amount.")
        with st.container(height=550):
            # st.html(render_chunks(chunks))
            st.html(render_chunks(chunks, cuts))

st.subheader("Chunk sizes")
size_table = pd.DataFrame({name: pd.Series([len(c) for c in chunks]) for name, chunks in methods.items()})
size_table.index = size_table.index + 1
size_table.index.name = "Chunk #"
st.bar_chart(size_table, stack=False)
