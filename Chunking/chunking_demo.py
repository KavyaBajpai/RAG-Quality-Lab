import sys

from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings

sys.stdout.reconfigure(encoding="utf-8")

CHUNK_SIZE = 600

full_text = open("data/photosynthesis.txt", encoding="utf-8").read()
start = full_text.index("=== Water photolysis ===")
end = full_text.index("=== Carbon concentrating mechanisms ===")
text = full_text[start:end].strip()

fixed_splitter = CharacterTextSplitter(separator="", chunk_size=CHUNK_SIZE, chunk_overlap=0)

recursive_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=0)

semantic_splitter = SemanticChunker(
    OllamaEmbeddings(model="nomic-embed-text"),
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=80,
)

semantic_std_splitter = SemanticChunker(
    OllamaEmbeddings(model="nomic-embed-text"),
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1,
)

semantic_iqr_splitter = SemanticChunker(
    OllamaEmbeddings(model="nomic-embed-text"),
    breakpoint_threshold_type="interquartile",
    breakpoint_threshold_amount=0.5,
)

semantic_gradient_splitter = SemanticChunker(
    OllamaEmbeddings(model="nomic-embed-text"),
    breakpoint_threshold_type="gradient",
    breakpoint_threshold_amount=80,
)

# splitters = {
#     "1. FIXED-SIZE": fixed_splitter,
#     "2. RECURSIVE": recursive_splitter,
#     "3. SEMANTIC": semantic_splitter,
# }
splitters = {
    "1. FIXED-SIZE": fixed_splitter,
    "2. RECURSIVE": recursive_splitter,
    "3. SEMANTIC (percentile)": semantic_splitter,
    "4. SEMANTIC (standard deviation)": semantic_std_splitter,
    "5. SEMANTIC (interquartile)": semantic_iqr_splitter,
    "6. SEMANTIC (gradient)": semantic_gradient_splitter,
}

print(f"Document excerpt: {len(text)} characters\n")

for name, splitter in splitters.items():
    chunks = splitter.split_text(text)
    print("=" * 80)
    print(f"{name}  ->  {len(chunks)} chunks")
    print("=" * 80)
    for i, chunk in enumerate(chunks, start=1):
        print(f"\n--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk)
    print()
