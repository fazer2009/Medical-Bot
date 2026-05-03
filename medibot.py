import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

DB_FAISS_PATH = "vectorstore/db_faiss"

# ── Cached resources ──
@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db

@st.cache_resource
def get_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.5,
        max_tokens=512,
        api_key=os.environ.get("GROQ_API_KEY"),
    )

def get_prompt():
    return ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful medical assistant. Use the following retrieved context to answer "
         "the user's question accurately. If you don't know the answer, say so clearly.\n\n"
         "Context:\n{context}"),
        ("human", "{question}"),
    ])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def build_rag_chain(vectorstore, llm):
    retriever = vectorstore.as_retriever(search_kwargs={'k': 3})
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | get_prompt()
        | llm
        | StrOutputParser()
    )
    return chain

# ── Page config ──
st.set_page_config(
    page_title="MediBot — AI Medical Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Session state ──
if "messages" not in st.session_state:
    st.session_state.messages = []
if "prefill" not in st.session_state:
    st.session_state.prefill = ""
if "show_home" not in st.session_state:
    st.session_state.show_home = True

chips = [
    "What is hypertension?",
    "Symptoms of diabetes",
    "How does cholesterol work?",
    "Causes of asthma",
]

# ── CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body,
[data-testid="stApp"],
[data-testid="stAppViewContainer"] {
    background: #eef2f8 !important;
    font-family: 'DM Sans', sans-serif !important;
}

.block-container { padding: 0 !important; max-width: 100% !important; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0c2340 !important;
    width: 230px !important; min-width: 230px !important;
}
section[data-testid="stSidebar"] > div { padding: 0 !important; }
[data-testid="stSidebarContent"] { padding: 0 !important; }
section[data-testid="stSidebar"] * {
    color: #b8cfe8 !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="column"] { padding: 0 4px !important; }

/* Chip buttons */
.stButton > button {
    background: #f7fafd !important;
    border: 1px solid #c8d8ea !important;
    border-radius: 20px !important;
    color: #2d5080 !important;
    font-size: 11px !important;
    font-family: 'DM Sans', sans-serif !important;
    padding: 6px 10px !important;
    height: auto !important;
    line-height: 1.4 !important;
    width: 100% !important;
    margin: 0 !important;
    cursor: pointer !important;
    transition: background 0.15s, color 0.15s !important;
}
.stButton > button:hover,
.stButton > button:focus {
    background: #0c2340 !important;
    color: #ffffff !important;
    border-color: #0c2340 !important;
}

/* Send button override */
.send-btn .stButton > button {
    background: #0c2340 !important;
    border-radius: 50px !important;
    color: white !important;
    font-size: 13px !important;
    padding: 10px 24px !important;
    height: 44px !important;
    font-weight: 500 !important;
    border: none !important;
}
.send-btn .stButton > button:hover {
    background: #1a4a7a !important;
    color: white !important;
}

/* Sidebar topic buttons */
.sb-topic .stButton > button {
    background: transparent !important;
    border: none !important;
    border-radius: 8px !important;
    color: #b8cfe8 !important;
    font-size: 12px !important;
    padding: 7px 10px !important;
    text-align: left !important;
    width: 100% !important;
}
.sb-topic .stButton > button:hover {
    background: rgba(255,255,255,0.07) !important;
    color: #ffffff !important;
}

/* Text input */
.stTextInput > label { display: none !important; }
.stTextInput > div > div {
    background: white !important;
    border: 1px solid rgba(0,0,0,0.12) !important;
    border-radius: 50px !important;
}
.stTextInput > div > div > input {
    padding: 10px 20px !important;
    font-size: 13.5px !important;
    font-family: 'DM Sans', sans-serif !important;
    color: #1a2a3a !important;
    border-radius: 50px !important;
    height: 44px !important;
    box-shadow: none !important;
}
.stTextInput > div > div > input:focus {
    box-shadow: 0 0 0 2px rgba(96,165,250,0.25) !important;
    border-color: #60a5fa !important;
}
[data-baseweb="input"] { border: none !important; }

/* Chat messages */
[data-testid="stChatMessage"] {
    background: white !important;
    border: 0.5px solid rgba(0,0,0,0.07) !important;
    border-radius: 14px !important;
    padding: 14px 18px !important;
    margin-bottom: 10px !important;
    font-size: 13.5px !important;
    line-height: 1.7 !important;
    color: #1a2a3a !important;
}

/* Hide chrome */
header[data-testid="stHeader"],
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════
# SIDEBAR
# ══════════════════════════════════
with st.sidebar:
    st.markdown("""
<div style="border-bottom:0.5px solid rgba(255,255,255,0.07);padding:20px 18px 16px">
  <div style="display:flex;align-items:center;gap:11px">
    <div style="width:38px;height:38px;border-radius:10px;background:rgba(255,255,255,0.08);
                display:flex;align-items:center;justify-content:center;font-size:20px;flex-shrink:0">🩺</div>
    <div>
      <div style="font-size:15px;font-weight:500;color:#ffffff !important;line-height:1.2">MediBot</div>
      <div style="font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#4a7aa0 !important;margin-top:2px">AI Medical Assistant</div>
    </div>
  </div>
</div>
<div style="padding:16px 16px 0;display:flex;flex-direction:column;gap:13px">
  <div>
    <div style="font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#345066 !important;margin-bottom:5px">System Status</div>
    <div style="display:flex;align-items:center;gap:8px;padding:7px 10px;border-radius:8px;
                border:0.5px solid rgba(255,255,255,0.06);background:rgba(255,255,255,0.04);font-size:11.5px">
      <div style="width:6px;height:6px;border-radius:50%;background:#34d399;flex-shrink:0;box-shadow:0 0 5px #34d39988"></div>Online &amp; Ready
    </div>
  </div>
  <div>
    <div style="font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#345066 !important;margin-bottom:5px">Model</div>
    <div style="display:flex;align-items:center;gap:8px;padding:7px 10px;border-radius:8px;
                border:0.5px solid rgba(255,255,255,0.06);background:rgba(255,255,255,0.04);font-size:11.5px">
      <div style="width:6px;height:6px;border-radius:50%;background:#60a5fa;flex-shrink:0"></div>LLaMA 3.1 · 8B Instant
    </div>
  </div>
  <div>
    <div style="font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#345066 !important;margin-bottom:5px">Knowledge Base</div>
    <div style="display:flex;align-items:center;gap:8px;padding:7px 10px;border-radius:8px;
                border:0.5px solid rgba(255,255,255,0.06);background:rgba(255,255,255,0.04);font-size:11.5px">
      <div style="width:6px;height:6px;border-radius:50%;background:#a78bfa;flex-shrink:0"></div>Gale Encyclopedia of Medicine
    </div>
  </div>
  <div style="background:rgba(52,211,153,0.06);border:0.5px solid rgba(52,211,153,0.18);
              border-radius:8px;padding:9px 11px;font-size:10.5px;line-height:1.6;color:#6fb89a !important">
    <span style="color:#34d399 !important;font-weight:500">Tip:</span> Ask about symptoms, conditions, treatments, or medications.
  </div>
  <div>
    <div style="font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#345066 !important;margin-bottom:4px">Quick Topics</div>
  </div>
</div>
""", unsafe_allow_html=True)

    topics = [
        ("🔴", "Cardiology"),
        ("🟣", "Neurology"),
        ("🟢", "Pulmonology"),
        ("🟡", "Medications"),
        ("🔵", "Diagnostics"),
    ]
    for icon, topic in topics:
        st.markdown('<div class="sb-topic">', unsafe_allow_html=True)
        if st.button(f"{icon}  {topic}", key=f"topic_{topic}"):
            st.session_state.prefill = f"Tell me about {topic}"
            st.session_state.show_home = False
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
<div style="border-top:0.5px solid rgba(255,255,255,0.06);padding:14px 16px;
            font-size:9.5px;color:#344f66 !important;line-height:1.55;text-align:center;margin-top:16px">
  For informational use only.<br>Always consult a qualified physician.
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════
# MAIN
# ══════════════════════════════════
_, center, _ = st.columns([0.5, 4, 0.5])

with center:

    # ── HOME SCREEN ──
    if st.session_state.show_home and not st.session_state.messages:
        st.markdown("""
<div style="display:flex;flex-direction:column;align-items:center;padding-top:44px;padding-bottom:20px">
  <div style="display:inline-flex;align-items:center;gap:6px;background:#0c2340;color:#7ab3d8;
              font-size:9px;letter-spacing:2px;text-transform:uppercase;
              padding:4px 14px;border-radius:20px;margin-bottom:16px">
    <div style="width:5px;height:5px;border-radius:50%;background:#34d399;flex-shrink:0"></div>
    RAG · POWERED BY FAISS + LLAMA
  </div>
  <div style="font-size:40px;font-weight:500;color:#0c1e30;margin-bottom:6px;text-align:center">MediBot</div>
  <div style="font-size:12.5px;color:#6b7a99;text-align:center;max-width:400px;line-height:1.7;margin-bottom:0">
    Ask me anything about medical conditions, symptoms, or treatments — I'll search my knowledge base to help.
  </div>
</div>
""", unsafe_allow_html=True)

        st.markdown("""
<div style="background:white;border:0.5px solid rgba(0,0,0,0.09);border-radius:18px;
            padding:26px 36px 20px;text-align:center;margin-bottom:14px">
  <div style="width:40px;height:40px;border-radius:50%;background:#f1f5f9;
              border:0.5px solid rgba(0,0,0,0.07);display:flex;align-items:center;
              justify-content:center;margin:0 auto 12px;font-size:18px">💬</div>
  <div style="font-size:18px;font-weight:500;color:#0c1e30;margin-bottom:6px">How can I help you today?</div>
  <div style="font-size:12px;color:#7a8aaa;line-height:1.65;margin-bottom:4px">
    Type your medical question below. I'll retrieve accurate information from the
    Gale Encyclopedia of Medicine and answer as clearly as possible.
  </div>
</div>
""", unsafe_allow_html=True)

        # Chip buttons
        c1, c2, c3, c4 = st.columns(4)
        for col, chip in zip([c1, c2, c3, c4], chips):
            with col:
                if st.button(chip, key=f"chip_{chip}"):
                    st.session_state.prefill = chip
                    st.session_state.show_home = False
                    st.rerun()

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # ── CHAT HISTORY ──
    else:
        st.markdown("<div style='padding-top:24px'></div>", unsafe_allow_html=True)
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # ── INPUT BAR ──
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    inp_col, btn_col = st.columns([5, 1])

    with inp_col:
        user_input = st.text_input(
            "q",
            value=st.session_state.prefill,
            placeholder="Ask a medical question...",
            label_visibility="hidden",
            key="main_input"
        )

    with btn_col:
        st.markdown('<div class="send-btn">', unsafe_allow_html=True)
        send = st.button("Send →", key="send_btn")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── PROCESS QUERY ──
    if send and user_input.strip():
        query = user_input.strip()
        st.session_state.prefill = ""
        st.session_state.show_home = False

        # Add user message
        st.session_state.messages.append({"role": "user", "content": query})

        # Stream RAG response
        try:
            vectorstore = get_vectorstore()
            llm = get_llm()
            rag_chain = build_rag_chain(vectorstore, llm)

            with st.chat_message("assistant"):
                result = st.write_stream(rag_chain.stream(query))

            st.session_state.messages.append({"role": "assistant", "content": result})

        except Exception as e:
            st.error(f"Error: {str(e)}")

        st.rerun()
