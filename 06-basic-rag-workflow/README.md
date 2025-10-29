# Module 06: Building a Basic RAG Workflow with LangGraph

## 🎯 Learning Objectives

By the end of this module, you will:
- Build a complete RAG system using LangGraph
- Implement document retrieval and generation
- Integrate vector stores with LangGraph
- Create a working chatbot with source citations
- Understand production-ready RAG patterns
- Debug and test your RAG workflow

---

## 🏗️ Architecture Overview

We'll build a RAG system with this flow:

```
User Query
    ↓
[Retrieve Documents] ← Vector Store
    ↓
[Rerank Documents] ← Optional enhancement
    ↓
[Generate Answer] ← LLM
    ↓
[Format Response with Citations]
    ↓
Response to User
```

---

## 📦 Setup and Dependencies

### Installation

```bash
# Core dependencies
pip install langgraph langchain langchain-openai langchain-community

# Vector store
pip install chromadb  # or pinecone-client, weaviate-client

# Document processing
pip install pypdf python-dotenv

# For embeddings
pip install openai tiktoken
```

### Environment Setup

Create `.env` file:
```bash
OPENAI_API_KEY=your_key_here
```

---

## 🎯 Step 1: Define State Schema

```python
# rag_state.py
from typing import TypedDict, List, Annotated
from langgraph.graph import add_messages

class RAGState(TypedDict):
    """State for RAG workflow"""
    
    # User input
    query: str
    
    # Retrieved context
    documents: List[dict]  # [{"content": str, "metadata": dict}, ...]
    
    # Generated response
    answer: str
    
    # Conversation history
    messages: Annotated[List[dict], add_messages]
    
    # Metadata
    retrieval_score: float
    num_documents_retrieved: int
    generation_time: float
```

---

## 🗂️ Step 2: Setup Vector Store

```python
# vector_store.py
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
import os

class DocumentStore:
    """Manages document storage and retrieval"""
    
    def __init__(self, persist_directory="./chroma_db"):
        self.embeddings = OpenAIEmbeddings()
        self.persist_directory = persist_directory
        self.vectorstore = None
        
    def load_documents(self, file_paths: List[str]):
        """Load and chunk documents"""
        documents = []
        
        for file_path in file_paths:
            # Load based on file type
            if file_path.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
            else:
                loader = TextLoader(file_path)
            
            docs = loader.load()
            documents.extend(docs)
        
        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )
        
        split_docs = text_splitter.split_documents(documents)
        return split_docs
    
    def create_vectorstore(self, documents):
        """Create vector store from documents"""
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        return self.vectorstore
    
    def load_vectorstore(self):
        """Load existing vector store"""
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        return self.vectorstore
    
    def search(self, query: str, k: int = 5):
        """Search for relevant documents"""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")
        
        results = self.vectorstore.similarity_search_with_score(
            query, k=k
        )
        
        # Format results
        formatted_docs = []
        for doc, score in results:
            formatted_docs.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score)
            })
        
        return formatted_docs

# Usage example
if __name__ == "__main__":
    store = DocumentStore()
    
    # Option 1: Create new store
    docs = store.load_documents(["sample_doc.txt"])
    store.create_vectorstore(docs)
    
    # Option 2: Load existing store
    # store.load_vectorstore()
    
    # Search
    results = store.search("What is machine learning?", k=3)
    print(results)
```

---

## 🤖 Step 3: Build RAG Nodes

```python
# rag_nodes.py
from typing import Dict
import time
from langchain_openai import ChatOpenAI
from rag_state import RAGState
from vector_store import DocumentStore

# Initialize components
llm = ChatOpenAI(model="gpt-4", temperature=0)
doc_store = DocumentStore()

def retrieve_documents(state: RAGState) -> Dict:
    """
    Node: Retrieve relevant documents
    """
    query = state["query"]
    
    # Search vector store
    documents = doc_store.search(query, k=5)
    
    # Calculate average retrieval score
    avg_score = sum(doc["score"] for doc in documents) / len(documents) if documents else 0
    
    return {
        "documents": documents,
        "num_documents_retrieved": len(documents),
        "retrieval_score": avg_score
    }


def rerank_documents(state: RAGState) -> Dict:
    """
    Node: Rerank documents by relevance (optional but recommended)
    """
    query = state["query"]
    documents = state["documents"]
    
    # Simple reranking: keep top 3 most relevant
    # In production, use a reranking model
    reranked = sorted(
        documents,
        key=lambda x: x["score"],
        reverse=False  # Lower score = more similar in some embeddings
    )[:3]
    
    return {"documents": reranked}


def generate_answer(state: RAGState) -> Dict:
    """
    Node: Generate answer using retrieved context
    """
    query = state["query"]
    documents = state["documents"]
    
    # Build context from documents
    context_parts = []
    for i, doc in enumerate(documents, 1):
        source = doc["metadata"].get("source", "Unknown")
        content = doc["content"]
        context_parts.append(f"[Source {i}: {source}]\n{content}")
    
    context = "\n\n".join(context_parts)
    
    # Create prompt
    prompt = f"""You are a helpful assistant. Answer the question based on the context provided.
    
Context:
{context}

Question: {query}

Instructions:
- Answer based ONLY on the provided context
- If the context doesn't contain relevant information, say "I don't have enough information"
- Cite which source(s) you used (e.g., "According to Source 1...")
- Be concise but complete

Answer:"""
    
    # Generate
    start_time = time.time()
    response = llm.invoke(prompt)
    generation_time = time.time() - start_time
    
    return {
        "answer": response.content,
        "generation_time": generation_time
    }


def format_response(state: RAGState) -> Dict:
    """
    Node: Format final response with metadata
    """
    answer = state["answer"]
    documents = state["documents"]
    
    # Add sources section
    sources = "\n\nSources:\n"
    for i, doc in enumerate(documents, 1):
        source = doc["metadata"].get("source", "Unknown")
        sources += f"{i}. {source}\n"
    
    formatted_answer = answer + sources
    
    # Update messages for conversation history
    messages = [
        {"role": "user", "content": state["query"]},
        {"role": "assistant", "content": formatted_answer}
    ]
    
    return {
        "answer": formatted_answer,
        "messages": messages
    }
```

---

## 🔗 Step 4: Build the Graph

```python
# rag_graph.py
from langgraph.graph import StateGraph, END
from rag_state import RAGState
from rag_nodes import (
    retrieve_documents,
    rerank_documents,
    generate_answer,
    format_response
)

def create_rag_graph():
    """Create the RAG workflow graph"""
    
    # Initialize graph
    workflow = StateGraph(RAGState)
    
    # Add nodes
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("rerank", rerank_documents)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("format", format_response)
    
    # Define flow
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "generate")
    workflow.add_edge("generate", "format")
    workflow.add_edge("format", END)
    
    # Compile
    app = workflow.compile()
    
    return app

# Create workflow
rag_app = create_rag_graph()
```

---

## 🚀 Step 5: Run the RAG System

```python
# main.py
import os
from dotenv import load_dotenv
from rag_graph import rag_app
from vector_store import DocumentStore

# Load environment variables
load_dotenv()

def setup_knowledge_base(doc_paths: List[str]):
    """One-time setup to create knowledge base"""
    print("Setting up knowledge base...")
    
    store = DocumentStore()
    docs = store.load_documents(doc_paths)
    store.create_vectorstore(docs)
    
    print(f"Indexed {len(docs)} document chunks")


def query_rag(question: str, verbose: bool = True):
    """Query the RAG system"""
    
    # Initial state
    initial_state = {
        "query": question,
        "documents": [],
        "answer": "",
        "messages": [],
        "retrieval_score": 0.0,
        "num_documents_retrieved": 0,
        "generation_time": 0.0
    }
    
    # Run workflow
    if verbose:
        print(f"\n{'='*60}")
        print(f"Query: {question}")
        print(f"{'='*60}\n")
    
    result = rag_app.invoke(initial_state)
    
    if verbose:
        print(f"Answer:\n{result['answer']}")
        print(f"\n{'='*60}")
        print(f"Metadata:")
        print(f"  - Documents retrieved: {result['num_documents_retrieved']}")
        print(f"  - Avg retrieval score: {result['retrieval_score']:.4f}")
        print(f"  - Generation time: {result['generation_time']:.2f}s")
        print(f"{'='*60}\n")
    
    return result


def interactive_mode():
    """Interactive chat mode"""
    print("RAG System Ready! (Type 'quit' to exit)")
    
    while True:
        query = input("\nYour question: ")
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not query.strip():
            continue
        
        try:
            query_rag(query)
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    # First time: setup knowledge base
    # setup_knowledge_base(["knowledge_doc1.txt", "knowledge_doc2.pdf"])
    
    # Interactive mode
    interactive_mode()
    
    # Or single query
    # query_rag("What is LangGraph?")
```

---

## 📊 Step 6: Enhanced with Streaming

```python
# streaming_rag.py
from rag_graph import create_rag_graph

def stream_rag_response(question: str):
    """Stream the RAG response in real-time"""
    
    app = create_rag_graph()
    
    initial_state = {
        "query": question,
        "documents": [],
        "answer": "",
        "messages": [],
        "retrieval_score": 0.0,
        "num_documents_retrieved": 0,
        "generation_time": 0.0
    }
    
    print(f"Question: {question}\n")
    print("Processing...")
    
    # Stream intermediate results
    for output in app.stream(initial_state):
        node_name = list(output.keys())[0]
        node_output = output[node_name]
        
        if node_name == "retrieve":
            print(f"✓ Retrieved {node_output['num_documents_retrieved']} documents")
        
        elif node_name == "rerank":
            print(f"✓ Reranked to top {len(node_output['documents'])} documents")
        
        elif node_name == "generate":
            print(f"✓ Generated answer ({node_output['generation_time']:.2f}s)")
        
        elif node_name == "format":
            print(f"\n{'='*60}")
            print(f"Answer:\n{node_output['answer']}")
            print(f"{'='*60}")

# Usage
stream_rag_response("Explain how transformers work")
```

---

## 🧪 Step 7: Testing and Evaluation

```python
# test_rag.py
import pytest
from rag_graph import rag_app

def test_retrieval():
    """Test document retrieval"""
    state = {
        "query": "test query",
        "documents": [],
        "answer": "",
        "messages": []
    }
    
    result = rag_app.invoke(state)
    
    assert result["num_documents_retrieved"] > 0
    assert len(result["documents"]) > 0
    assert result["retrieval_score"] >= 0


def test_answer_generation():
    """Test answer includes query context"""
    state = {
        "query": "What is Python?",
        "documents": [],
        "answer": "",
        "messages": []
    }
    
    result = rag_app.invoke(state)
    
    assert result["answer"] != ""
    assert len(result["answer"]) > 10


def test_source_citation():
    """Test that sources are cited"""
    state = {
        "query": "test query",
        "documents": [],
        "answer": "",
        "messages": []
    }
    
    result = rag_app.invoke(state)
    
    assert "Source" in result["answer"]


# Evaluation metrics
def calculate_metrics(test_queries):
    """Calculate system metrics"""
    total_time = 0
    scores = []
    
    for query in test_queries:
        state = {"query": query, "documents": [], "answer": "", "messages": []}
        result = rag_app.invoke(state)
        
        total_time += result["generation_time"]
        scores.append(result["retrieval_score"])
    
    print(f"Average response time: {total_time / len(test_queries):.2f}s")
    print(f"Average retrieval score: {sum(scores) / len(scores):.4f}")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__])
    
    # Evaluate
    test_queries = [
        "What is machine learning?",
        "How do neural networks work?",
        "Explain gradient descent"
    ]
    calculate_metrics(test_queries)
```

---

## 🎯 Complete Working Example

Here's a complete, minimal example you can run:

```python
# simple_rag.py
"""
Minimal working RAG system with LangGraph
Run: python simple_rag.py
"""

import os
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Set your API key
os.environ["OPENAI_API_KEY"] = "your-key-here"

# State
class State(TypedDict):
    query: str
    documents: List[Dict]
    answer: str

# Components
llm = ChatOpenAI(model="gpt-3.5-turbo")
embeddings = OpenAIEmbeddings()

# Sample documents (in production, load from files)
sample_docs = [
    "LangGraph is a library for building stateful, multi-actor applications with LLMs.",
    "LangGraph uses graph-based workflows for complex AI applications.",
    "RAG stands for Retrieval-Augmented Generation, combining retrieval and generation.",
    "Vector stores enable semantic search by storing document embeddings."
]

# Create vector store
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200)
chunks = text_splitter.create_documents(sample_docs)
vectorstore = Chroma.from_documents(chunks, embeddings)

# Nodes
def retrieve(state: State) -> Dict:
    results = vectorstore.similarity_search(state["query"], k=2)
    docs = [{"content": doc.page_content} for doc in results]
    return {"documents": docs}

def generate(state: State) -> Dict:
    context = "\n".join([doc["content"] for doc in state["documents"]])
    prompt = f"Context:\n{context}\n\nQuestion: {state['query']}\n\nAnswer:"
    response = llm.invoke(prompt)
    return {"answer": response.content}

# Build graph
graph = StateGraph(State)
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.set_entry_point("retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)
app = graph.compile()

# Run
result = app.invoke({
    "query": "What is LangGraph?",
    "documents": [],
    "answer": ""
})

print(f"Question: {result['query']}")
print(f"\nAnswer: {result['answer']}")
print(f"\nRetrieved {len(result['documents'])} documents")
```

---

## 🎯 Practical Exercises

### Exercise 1: Add Query Reformulation

Enhance the system to reformulate unclear queries before retrieval.

**Hint**: Add a node before `retrieve` that uses an LLM to improve the query.

### Exercise 2: Implement Confidence Scoring

Add a node that scores answer confidence and handles low-confidence cases.

### Exercise 3: Multi-Query Retrieval

Modify retrieval to generate multiple query variations and combine results.

---

## 📝 Best Practices

### ✅ DO:
- **Chunk appropriately**: 500-1000 tokens with 10-20% overlap
- **Use metadata**: Store source, page, date with each chunk
- **Rerank results**: Don't rely solely on similarity scores
- **Cite sources**: Always attribute information
- **Handle failures**: Graceful fallbacks for retrieval/generation errors

### ❌ DON'T:
- **Over-retrieve**: More docs ≠ better answers (context limit)
- **Ignore scores**: Low similarity = potentially irrelevant
- **Skip preprocessing**: Clean and normalize text
- **Forget timestamps**: Old data can mislead
- **Hard-code prompts**: Make them configurable

---

## 🐛 Common Issues and Solutions

### Issue 1: Poor Retrieval Quality
```python
# Solution: Improve chunking and add metadata
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,  # Increased overlap
    separators=["\n## ", "\n\n", "\n", ". ", " "]  # Smart separators
)
```

### Issue 2: Slow Response Time
```python
# Solution: Reduce documents and use caching
def retrieve_documents(state: State) -> Dict:
    # Cache recent queries
    cache_key = hash(state["query"])
    if cache_key in cache:
        return {"documents": cache[cache_key]}
    
    # Retrieve fewer docs
    documents = doc_store.search(state["query"], k=3)  # Reduced from 5
    cache[cache_key] = documents
    return {"documents": documents}
```

### Issue 3: Hallucination Despite Context
```python
# Solution: Stronger prompt constraints
prompt = f"""STRICT INSTRUCTION: Answer using ONLY the context below. 
If the context doesn't contain the answer, respond with exactly: 
"I don't have information about that in my knowledge base."

Context:
{context}

Question: {query}

Answer:"""
```

---

## 📝 Revision Summary

### What We Built
- ✅ Complete RAG system with LangGraph
- ✅ Vector store integration (ChromaDB)
- ✅ Document retrieval and reranking
- ✅ LLM-powered answer generation
- ✅ Source citation
- ✅ Streaming support
- ✅ Testing framework

### Key Components
1. **State**: Typed schema for data flow
2. **Nodes**: Retrieve, rerank, generate, format
3. **Graph**: Linear workflow (can be enhanced)
4. **Vector Store**: Semantic search capability

### Next Steps
This is a **basic** RAG system. In the next module, we'll make it **agentic**!

---

## ❓ Quiz Questions

### Question 1
Why do we rerank documents after retrieval?
<details>
<summary>Answer</summary>
Initial vector similarity doesn't always perfectly match relevance. Reranking uses more sophisticated models to better prioritize documents specifically for the query, improving answer quality while reducing context size.
</details>

### Question 2
What's the purpose of chunk overlap?
<details>
<summary>Answer</summary>
Overlap ensures important information near chunk boundaries isn't lost. It helps maintain context continuity, especially for concepts that span multiple sentences or paragraphs.
</details>

### Question 3
Why cite sources in the answer?
<details>
<summary>Answer</summary>
Source citation provides:
- Transparency and trust
- Ability to verify information
- Attribution for factual claims
- Debugging aid (trace bad answers to bad documents)
</details>

---

## 🚀 Next Module

You've built a working RAG system! Now let's make it **agentic**.

**Next**: [07 - Adding Agency and Decision-Making](../07-adding-agency/README.md)

Learn to add reasoning, self-correction, and adaptive behavior!

---

*Module 06 - Updated October 2025*
