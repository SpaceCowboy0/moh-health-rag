import streamlit as st

from rag import config
from rag.answer import answer
from rag.index import Index, load_embedder

st.set_page_config(page_title="MOH Health RAG", page_icon="🩺")
st.title("🩺 MOH Health RAG")
st.caption(
    "Student project, not affiliated with the Ministry of Health. Awareness only, not medical advice. "
    "مشروع طلابي غير تابع لوزارة الصحة، للتوعية فقط وليس بديلًا عن الطبيب."
)


@st.cache_resource
def get_index():
    return Index.load(config.INDEX_DIR, load_embedder())


if not (config.INDEX_DIR / "chunks.json").exists():
    st.error("Run `python -m rag.ingest` first to download and index the documents.")
    st.stop()

question = st.chat_input("اسأل بالعربي أو English")
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("..."):
            result = answer(question, get_index())
        if result["emergency"]:
            st.error(result["emergency"])
        if result["text"]:
            st.write(result["text"])
        else:
            st.info("No generated answer. These are the closest passages. | هذي أقرب المقاطع من المصادر.")
        for number, passage in enumerate(result["passages"], 1):
            page = f", p. {passage['page']}" if passage["page"] else ""
            with st.expander(f"[{number}] {passage['title']}{page}", expanded=not result["text"]):
                st.write(passage["text"])
                st.link_button("Source | المصدر", passage["url"])
