from __future__ import annotations

import os
import tempfile
from typing import Annotated, Any, Dict, Optional, TypedDict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import requests
from dotenv import load_dotenv

load_dotenv()

# -------------------
# 1. LLM + Embeddings
# -------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    )
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# -------------------
# 2. PDF retriever store (in-memory per thread)
# -------------------
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _get_retriever(thread_id: Optional[str]):
    """Get retriever for a specific thread"""
    if thread_id and thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """Ingest PDF and create vector store for the thread"""
    if not file_bytes:
        raise ValueError("No PDF bytes received")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        pdf_path = tmp.name

    try:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = splitter.split_documents(docs)

        vectorstore = FAISS.from_documents(chunks, embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(pdf_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return _THREAD_METADATA[str(thread_id)]

    finally:
        try:
            os.remove(pdf_path)
        except OSError:
            pass

# -------------------
# 3. Tools
# -------------------
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Calculate two numbers with basic operations.
    
    Args:
        first_num: First number
        second_num: Second number
        operation: Operation type - 'add', 'sub', 'mul', or 'div'
    
    Returns:
        Dictionary with result or error message
    """
    if operation == "add":
        return {"result": first_num + second_num}
    if operation == "sub":
        return {"result": first_num - second_num}
    if operation == "mul":
        return {"result": first_num * second_num}
    if operation == "div":
        if second_num == 0:
            return {"error": "Division by zero"}
        return {"result": first_num / second_num}
    return {"error": "Invalid operation"}


@tool
def get_stock_price(symbol: str) -> dict:
    """Get current stock price for a given symbol.
    
    Args:
        symbol: Stock ticker symbol (e.g., 'AAPL', 'GOOGL')
    
    Returns:
        Dictionary with stock price information
    """
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    )
    try:
        response = requests.get(url, timeout=10)
        return response.json()
    except Exception as e:
        return {"error": str(e)}


@tool
def rag_tool(query: str, thread_id: Optional[str] = None) -> dict:
    """Search in the uploaded PDF document for relevant information.
    
    Args:
        query: The search query or question about the PDF
        thread_id: Thread identifier to retrieve the correct document
    
    Returns:
        Dictionary with context from the PDF and metadata
    """
    retriever = _get_retriever(thread_id)
    if not retriever:
        return {"error": "No PDF uploaded for this chat. Please upload a PDF first."}

    try:
        docs = retriever.invoke(query)
        return {
            "query": query,
            "context": [d.page_content for d in docs],
            "metadata": [d.metadata for d in docs],
            "source": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
        }
    except Exception as e:
        return {"error": f"Error retrieving from PDF: {str(e)}"}


tools = [search_tool, calculator, get_stock_price, rag_tool]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 4. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------
# 5. Nodes
# -------------------
def chat_node(state: ChatState, config=None):
    """Main chat node that processes messages"""
    thread_id = None
    if config:
        thread_id = config.get("configurable", {}).get("thread_id")

    system = SystemMessage(
        content=(
            "You are a helpful AI assistant with multiple capabilities. "
            "You can search the web, perform calculations, get stock prices, and answer questions about uploaded PDFs. "
            "For PDF-related questions, use the rag_tool and pass the thread_id. "
            "Always provide clear and helpful responses."
        )
    )

    messages = [system, *state["messages"]]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# -------------------
# 6. Graph (NO SQLITE)
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile()

# -------------------
# 7. Helpers (FIXED)
# -------------------
def thread_has_document(thread_id: str) -> bool:
    """Check if a thread has an uploaded document.
    
    Args:
        thread_id: Thread identifier
    
    Returns:
        True if thread has a document, False otherwise
    """
    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(thread_id: str) -> dict:
    """Get document metadata for a thread.
    
    Args:
        thread_id: Thread identifier
    
    Returns:
        Dictionary with document metadata (filename, chunks, pages)
    """
    return _THREAD_METADATA.get(str(thread_id), {})


def retrieve_all_threads() -> list:
    """Retrieve all thread IDs that have been created.
    
    Returns:
        List of thread IDs (empty since no database)
    """
    return []


def get_all_thread_ids() -> list:
    """Get all thread IDs that have documents.
    
    Returns:
        List of thread IDs with uploaded documents
    """
    return list(_THREAD_RETRIEVERS.keys())