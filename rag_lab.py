import streamlit as st

st.set_page_config(page_title="RAG Lab", layout="wide")

chunking_page = st.Page("Chunking/chunking_visualizer.py", title="Step 1: Chunking", icon="✂️")
retrieval_page = st.Page("Retrieval/retrieval_visualizer.py", title="Step 2: Retrieval & answers", icon="🔍")

page = st.navigation([chunking_page, retrieval_page])
page.run()
