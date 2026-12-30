# RAG Lab

A Streamlit app for exploring Retrieval-Augmented Generation step by step.

1. **Chunking**: compare ways of splitting text into chunks.
2. **Retrieval & answers**: compare BM25, vector, hybrid, MMR and multi-query retrieval, with answers generated through Groq.

## Run locally

Requires Python 3.11 and a [Groq API key](https://console.groq.com/keys).

    pip install -r requirements.txt

Create `.streamlit/secrets.toml`:

    GROQ_API_KEY = "your-key"

Then:

    streamlit run rag_lab.py

The `*_demo.py` scripts are earlier command-line versions that use a local Ollama install; they need `langchain-ollama` as well.

## Data

The retrieval page uses Solar System articles and the [SciFact](https://github.com/allenai/scifact) dataset. Both keep their original licenses.
