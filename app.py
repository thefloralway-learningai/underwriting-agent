import streamlit as st
import os
import tempfile
import json
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# CONFIGURATION
# ==========================================
LLM_MODEL = "qwen2.5:14b"
EMBED_MODEL = "nomic-embed-text"
DB_DIR = "./chroma_db"

st.set_page_config(page_title="AI Underwriting Agent", layout="wide")

# ==========================================
# 1. INITIALIZE AI COMPONENTS
# ==========================================
@st.cache_resource
def get_embedding_model():
    return OllamaEmbeddings(model=EMBED_MODEL)

@st.cache_resource
def get_llm():
    # Temperature = 0 for consistency/strictness
    # format="json" ensures the model outputs valid JSON
    return ChatOllama(model=LLM_MODEL, temperature=0, format="json")

def process_policy_document(uploaded_file):
    """
    Reads PDF, splits it into chunks, and saves to Vector DB.
    """
    if uploaded_file is None:
        return None

    # Save uploaded file to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    try:
        # Load and split PDF
        loader = PyPDFLoader(tmp_file_path)
        docs = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(docs)

        # Initialize ChromaDB
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=get_embedding_model(),
            persist_directory=DB_DIR,
            collection_name="policy_docs"
        )
        return vectorstore
    finally:
        os.remove(tmp_file_path)

def get_retriever():
    """Load existing Vector DB if available"""
    if os.path.exists(DB_DIR):
        vectorstore = Chroma(
            persist_directory=DB_DIR, 
            embedding_function=get_embedding_model(),
            collection_name="policy_docs"
        )
        return vectorstore.as_retriever(search_kwargs={"k": 3})
    return None

# ==========================================
# 2. DEFINE THE UNDERWRITING CHAIN
# ==========================================
def analyze_application(retriever, customer_profile):
    llm = get_llm()
    
    # System Prompt: Defines the persona and strict rules
    template = """You are a Senior Credit Underwriter. Your job is to assess a loan application based STRICTLY on the provided Policy Context.

    POLICY CONTEXT:
    {context}

    APPLICANT PROFILE:
    {question}

    INSTRUCTIONS:
    1. Compare the Applicant Profile against the Policy Context.
    2. Check for eligibility (Age, Income, Credit History, DTI, etc.).
    3. If ANY criteria is not met, the decision must be "REJECT".
    4. Provide a reasoning for your decision citing specific policy rules.
    5. Output MUST be a raw JSON object with no markdown formatting.

    OUTPUT FORMAT (JSON):
    {{
        "decision": "APPROVE" | "REJECT" | "REVIEW",
        "risk_score": <integer_0_to_100>,
        "reasoning": "<explanation>",
        "policy_violations": ["<violation_1>", "<violation_2>"]
    }}
    """
    
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain.invoke(customer_profile)

# ==========================================
# 3. UI LAYOUT (Streamlit)
# ==========================================
st.title("🏦 AI Underwriting Agent (Local)")
st.caption(f"Powered by **{LLM_MODEL}** & **LangChain** running on Apple Silicon")

# Sidebar: Knowledge Base Management
with st.sidebar:
    st.header("1. Policy Knowledge Base")
    uploaded_file = st.file_uploader("Upload Lending Policy (PDF)", type="pdf")
    
    if uploaded_file and st.button("Process & Ingest Policy"):
        with st.spinner("Reading and embedding policy..."):
            process_policy_document(uploaded_file)
            st.success("✅ Policy ingested into Vector Database!")

    if st.button("Clear Database"):
        if os.path.exists(DB_DIR):
            import shutil
            shutil.rmtree(DB_DIR)
            st.warning("Database cleared. Please re-upload policy.")

# Main Area: Underwriting
st.header("2. Loan Application Assessment")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Applicant Profile")
    default_profile = """
    Name: Nguyen Van A
    Age: 25
    Occupation: Software Engineer
    Monthly Income: 25,000,000 VND
    Loan Amount: 100,000,000 VND
    Credit History: No bad debt.
    Existing Loans: Credit card limit 20M.
    """
    profile_input = st.text_area("Enter Applicant Details:", value=default_profile.strip(), height=300)
    
    analyze_btn = st.button("⚡ Analyze Application", type="primary")

with col2:
    st.subheader("Underwriting Decision")
    if analyze_btn:
        retriever = get_retriever()
        if not retriever:
            st.error("⚠️ No Policy found! Please upload a PDF policy in the sidebar first.")
        else:
            with st.spinner("🤖 Analyzing risks based on policy..."):
                try:
                    # Run the chain
                    result_json_str = analyze_application(retriever, profile_input)
                    
                    # Parse JSON string to Object
                    import json
                    try:
                        decision_data = json.loads(result_json_str)
                        
                        # Display nicely
                        status = decision_data.get("decision", "UNKNOWN")
                        if status == "APPROVE":
                            st.success(f"## ✅ DECISION: {status}")
                        elif status == "REJECT":
                            st.error(f"## ❌ DECISION: {status}")
                        else:
                            st.warning(f"## ⚠️ DECISION: {status}")
                        
                        st.metric("Risk Score", f"{decision_data.get('risk_score')}/100")
                        
                        st.markdown("### 📝 Reasoning")
                        st.write(decision_data.get("reasoning"))
                        
                        if decision_data.get("policy_violations"):
                            st.markdown("### 🚫 Violations")
                            for v in decision_data.get("policy_violations"):
                                st.error(f"- {v}")
                                
                        with st.expander("View Raw JSON Output"):
                            st.json(decision_data)

                    except json.JSONDecodeError:
                        st.error("Model did not return valid JSON. Raw output:")
                        st.write(result_json_str)
                        
                except Exception as e:
                    st.error(f"An error occurred: {e}")