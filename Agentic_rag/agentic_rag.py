# from dotenv import load_dotenv
# load_dotenv()
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver

import streamlit as stream
import atexit
import os
import uuid
import shutil

# # API key: Streamlit secrets (production) or .env (local)
if not os.environ.get("GOOGLE_API_KEY"):
    try:
        os.environ["GOOGLE_API_KEY"] = stream.secrets["GOOGLE_API_KEY"]
    except (KeyError, FileNotFoundError):
        pass

#define data in the st session state


SYSTEM_PROMPT = """You are a document question-answering assistant.

Rules:
1. Always call retrieve_tool before answering.
2. Answer only from retrieved document content — no outside knowledge.
3. If the answer isn't in the document, say: I don't know based on the uploaded document.
4. If the question is unrelated, say: I can only answer questions about the uploaded document.
5. Keep answers concise. No tool names, JSON, or internal reasoning in your reply.

Answer style:
- Simple facts → one short sentence.
- Lists → short bullet points.
- Summaries → brief paragraph."""

def init_state():
    defaults = {
        "session_id": uuid.uuid4().hex,
        "session_folder": None,
        "vectorstore": None,
        "agent": None,
        "messages": [],
        "document_uploaded": False,
    }

    for key, value in defaults.items():
        if key not in stream.session_state:
            stream.session_state[key] = value

init_state()

SESSION_FOLDER = f"sessions/{stream.session_state.session_id}"

def _cleanup_on_exit(path: str):
    """Hard-delete the session folder and all PDFs inside it."""
    if path and os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)

atexit.register(_cleanup_on_exit)


def clear_session_data():
    """Remove on-disk PDFs and in-memory RAG state for this browser session."""
    folder = stream.session_state.session_folder or SESSION_FOLDER
    _cleanup_on_exit(folder)
    stream.session_state.vectorstore = None
    stream.session_state.agent = None
    stream.session_state.messages = []
    stream.session_state.document_uploaded = False
    stream.session_state.session_folder = None


def process_uploads(files):
    """Replace any previous upload with a fresh vectorstore and agent."""
    clear_session_data()

    os.makedirs(SESSION_FOLDER, exist_ok=True)
    for file in files:
        dest = os.path.join(SESSION_FOLDER, file.name)
        with open(dest, "wb") as f:
            f.write(file.getvalue())

    # vectorstore = build_vectorstore(SESSION_FOLDER)
    # agent = build_agent(vectorstore)

    loader = PyPDFDirectoryLoader(SESSION_FOLDER)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = InMemoryVectorStore.from_documents(
        documents=texts,
        embedding=embeddings
    )
    
    @tool
    def retrieve_tool(query: str) -> str:
        """Retrieve relevant passages from the uploaded documents. Always call this first."""
        docs = vectorstore.similarity_search(query, k=4)
        return "\n\n".join(doc.page_content for doc in docs) or "No relevant content found."

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    memory = InMemorySaver()
    agent = create_agent(
        tools=[retrieve_tool],
        model=llm,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=memory
    )


    stream.session_state.vectorstore = vectorstore
    stream.session_state.agent = agent
    stream.session_state.session_folder = SESSION_FOLDER
    stream.session_state.document_uploaded = True

def get_answer(query: str) -> str:
    try:
        response = stream.session_state.agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            {"configurable": {"thread_id": stream.session_state.session_id}},
        )
        content = response["messages"][-1].content
        return content[0]["text"] if isinstance(content, list) else content
    except Exception as e:
        print(f"Agent error: {e}")
        return "Something went wrong. Please try again."


stream.subheader("AI Bot with RAG Tool 🤖")

if not stream.session_state.document_uploaded:
    uploaded_files = stream.file_uploader(
        label="Upload a PDF document",
        type=["pdf"],
        accept_multiple_files=True,
        key="file_uploader"
    )

    if uploaded_files:
        with stream.spinner("Processing document..."):
            try:
                process_uploads(uploaded_files)
                stream.rerun()
            except Exception as e:
                stream.error(f"Something went wrong while processing the document: {e}")

#chat UI
if stream.session_state.document_uploaded and stream.session_state.agent:
    col1, col2 = stream.columns([4, 1])
    with col1:
        stream.caption("Ask questions about your uploaded document.")
    with col2:
        if stream.button("Clear & upload new", type="secondary"):
            clear_session_data()
            stream.rerun()

    for message in stream.session_state.messages:
        stream.chat_message(message["role"]).markdown(message["content"])
    
    if query := stream.chat_input("Ask anything about the uploaded document 👨:"):
        stream.session_state.messages.append({"role": "user", "content": query})
        stream.chat_message("user").markdown(query)

        with stream.spinner("Thinking..."):
            answer = get_answer(query)

        stream.chat_message("assistant").markdown(answer)
        stream.session_state.messages.append({"role": "assistant", "content": answer})