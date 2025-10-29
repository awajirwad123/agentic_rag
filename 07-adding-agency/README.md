# Module 07: Adding Agency and Decision-Making

## 🎯 Learning Objectives

By the end of this module, you will:
- Transform basic RAG into an agentic system
- Implement the ReAct (Reason + Act) pattern
- Add self-reflection and validation
- Create adaptive retrieval strategies
- Build iterative refinement loops
- Handle uncertainty and edge cases

---

## 🧠 From Basic to Agentic RAG

### The Transformation

```
BASIC RAG (Module 06):
Query → Retrieve → Generate → Answer
(Fixed pipeline, no thinking)

AGENTIC RAG (This Module):
Query → Analyze → Plan → Execute → Validate → Refine → Answer
(Adaptive, self-correcting, reasoning)
```

---

## 🎨 Architecture: Agentic RAG

```
                      USER QUERY
                          ↓
                  ┌───────────────┐
                  │ QUERY         │
                  │ ANALYZER      │ ← "What kind of question?"
                  └───────┬───────┘
                          ↓
                  ┌───────────────┐
                  │ STRATEGY      │ ← "How should I approach this?"
                  │ PLANNER       │
                  └───────┬───────┘
                          ↓
              ┌───────────┴────────────┐
              ↓                        ↓
      ┌──────────────┐         ┌──────────────┐
      │ RETRIEVAL    │         │ ALTERNATIVE  │
      │ AGENT        │         │ TOOLS        │
      └──────┬───────┘         └──────┬───────┘
              │                        │
              └────────┬───────────────┘
                       ↓
               ┌──────────────┐
               │ SYNTHESIZER  │ ← Generate draft
               └──────┬───────┘
                       ↓
               ┌──────────────┐
               │ VALIDATOR    │ ← "Is this good enough?"
               └──────┬───────┘
                       ↓
               ┌──────┴──────┐
          YES ↓              ↓ NO
     ┌──────────────┐  ┌──────────────┐
     │ FINAL        │  │ REFINE &     │
     │ RESPONSE     │  │ RETRY        │
     └──────────────┘  └──────┬───────┘
                               ↓
                         (Loop back)
```

---

## 📋 Step 1: Enhanced State with Agency

```python
# agentic_state.py
from typing import TypedDict, List, Dict, Annotated, Literal
from langgraph.graph import add_messages

class AgenticRAGState(TypedDict):
    """Enhanced state for agentic RAG"""
    
    # Input
    query: str
    original_query: str  # Keep original for reference
    
    # Analysis
    query_type: Literal["factual", "comparative", "procedural", "analytical", "conversational"]
    complexity: Literal["simple", "medium", "complex"]
    required_steps: List[str]
    
    # Strategy
    retrieval_strategy: str
    should_decompose: bool
    sub_queries: List[str]
    
    # Retrieval
    documents: List[Dict]
    retrieval_attempts: int
    max_retrieval_attempts: int
    
    # Generation
    draft_answer: str
    final_answer: str
    
    # Validation
    is_valid: bool
    validation_feedback: str
    confidence_score: float
    
    # Iteration
    iteration_count: int
    max_iterations: int
    
    # Memory
    messages: Annotated[List[Dict], add_messages]
    
    # Metadata
    reasoning_trace: List[str]  # Track decision-making
```

---

## 🔍 Step 2: Query Analysis Node

```python
# agentic_nodes.py
from typing import Dict
from langchain_openai import ChatOpenAI
from agentic_state import AgenticRAGState

llm = ChatOpenAI(model="gpt-4", temperature=0)

def analyze_query(state: AgenticRAGState) -> Dict:
    """
    Analyze query to determine type, complexity, and approach
    """
    query = state["query"]
    
    analysis_prompt = f"""Analyze this user query and provide:
    1. Query type: factual, comparative, procedural, analytical, or conversational
    2. Complexity: simple, medium, or complex
    3. Whether it should be decomposed into sub-questions
    
    Query: "{query}"
    
    Respond in JSON format:
    {{
        "query_type": "...",
        "complexity": "...",
        "should_decompose": true/false,
        "reasoning": "..."
    }}
    """
    
    response = llm.invoke(analysis_prompt)
    
    # Parse response (simplified - use json.loads in production)
    import json
    try:
        analysis = json.loads(response.content)
    except:
        # Fallback
        analysis = {
            "query_type": "factual",
            "complexity": "simple",
            "should_decompose": False,
            "reasoning": "Failed to parse analysis"
        }
    
    reasoning_trace = [
        f"Query Analysis: {analysis['reasoning']}"
    ]
    
    return {
        "query_type": analysis["query_type"],
        "complexity": analysis["complexity"],
        "should_decompose": analysis["should_decompose"],
        "reasoning_trace": reasoning_trace
    }
```

---

## 🗺️ Step 3: Strategy Planning Node

```python
def plan_strategy(state: AgenticRAGState) -> Dict:
    """
    Determine retrieval strategy based on query analysis
    """
    query_type = state["query_type"]
    complexity = state["complexity"]
    should_decompose = state["should_decompose"]
    
    # Define strategies
    strategies = {
        "factual": "direct_retrieval",
        "comparative": "multi_entity_retrieval",
        "procedural": "sequential_retrieval",
        "analytical": "comprehensive_retrieval",
        "conversational": "context_aware_retrieval"
    }
    
    retrieval_strategy = strategies.get(query_type, "direct_retrieval")
    
    # Plan sub-queries if needed
    sub_queries = []
    if should_decompose:
        sub_queries = generate_sub_queries(state)
    
    # Determine required steps
    required_steps = ["retrieve", "generate", "validate"]
    if complexity == "complex":
        required_steps.insert(1, "rerank")
        required_steps.append("refine")
    
    reasoning = f"Strategy: {retrieval_strategy} for {query_type} query (complexity: {complexity})"
    
    return {
        "retrieval_strategy": retrieval_strategy,
        "sub_queries": sub_queries,
        "required_steps": required_steps,
        "reasoning_trace": state["reasoning_trace"] + [reasoning]
    }


def generate_sub_queries(state: AgenticRAGState) -> List[str]:
    """
    Decompose complex query into sub-queries
    """
    query = state["query"]
    
    decomposition_prompt = f"""Break down this complex question into 2-4 simpler sub-questions 
    that, when answered together, would answer the original question.
    
    Original question: "{query}"
    
    Respond with a JSON list of sub-questions:
    ["sub-question 1", "sub-question 2", ...]
    """
    
    response = llm.invoke(decomposition_prompt)
    
    import json
    try:
        sub_queries = json.loads(response.content)
    except:
        sub_queries = [query]  # Fallback to original
    
    return sub_queries
```

---

## 🔍 Step 4: Adaptive Retrieval Agent

```python
from vector_store import DocumentStore

doc_store = DocumentStore()

def adaptive_retrieve(state: AgenticRAGState) -> Dict:
    """
    Retrieve documents using adaptive strategy
    """
    strategy = state["retrieval_strategy"]
    query = state["query"]
    sub_queries = state.get("sub_queries", [])
    
    all_documents = []
    
    if strategy == "direct_retrieval":
        # Simple retrieval
        docs = doc_store.search(query, k=5)
        all_documents = docs
    
    elif strategy == "multi_entity_retrieval":
        # Retrieve for each sub-query and combine
        for sub_q in sub_queries or [query]:
            docs = doc_store.search(sub_q, k=3)
            all_documents.extend(docs)
    
    elif strategy == "comprehensive_retrieval":
        # Cast wider net
        docs = doc_store.search(query, k=10)
        all_documents = docs
    
    else:
        # Default
        docs = doc_store.search(query, k=5)
        all_documents = docs
    
    # Deduplicate
    seen = set()
    unique_docs = []
    for doc in all_documents:
        content_hash = hash(doc["content"])
        if content_hash not in seen:
            seen.add(content_hash)
            unique_docs.append(doc)
    
    reasoning = f"Retrieved {len(unique_docs)} documents using {strategy}"
    
    return {
        "documents": unique_docs,
        "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
        "reasoning_trace": state["reasoning_trace"] + [reasoning]
    }
```

---

## ✍️ Step 5: Generation with Reasoning

```python
def generate_with_reasoning(state: AgenticRAGState) -> Dict:
    """
    Generate answer with explicit reasoning
    """
    query = state["query"]
    documents = state["documents"]
    query_type = state["query_type"]
    
    # Build context
    context = "\n\n".join([
        f"[Doc {i+1}]: {doc['content']}" 
        for i, doc in enumerate(documents)
    ])
    
    # Adapt prompt based on query type
    if query_type == "comparative":
        instruction = "Compare and contrast the relevant information. Highlight key differences and similarities."
    elif query_type == "procedural":
        instruction = "Provide step-by-step instructions in a clear, ordered format."
    elif query_type == "analytical":
        instruction = "Analyze the information and provide insights. Identify patterns, trends, or implications."
    else:
        instruction = "Answer the question clearly and concisely."
    
    prompt = f"""You are an expert assistant. Use the provided context to answer the question.

Context:
{context}

Question: {query}

Instructions:
{instruction}

IMPORTANT:
1. Base your answer ONLY on the provided context
2. If information is insufficient, acknowledge limitations
3. Cite which document(s) support each claim (e.g., "According to Doc 1...")
4. Show your reasoning explicitly

Answer:"""
    
    response = llm.invoke(prompt)
    
    return {
        "draft_answer": response.content,
        "reasoning_trace": state["reasoning_trace"] + ["Generated answer using context"]
    }
```

---

## ✅ Step 6: Self-Validation Node

```python
def validate_answer(state: AgenticRAGState) -> Dict:
    """
    Validate the generated answer
    """
    query = state["query"]
    answer = state["draft_answer"]
    documents = state["documents"]
    
    validation_prompt = f"""Evaluate this answer for quality and accuracy.

Question: {query}

Answer: {answer}

Available Context (summarized): {len(documents)} documents retrieved

Evaluation criteria:
1. Relevance: Does it answer the question?
2. Accuracy: Is it supported by the context?
3. Completeness: Is it sufficiently detailed?
4. Clarity: Is it well-structured and understandable?

Respond in JSON:
{{
    "is_valid": true/false,
    "confidence_score": 0.0-1.0,
    "feedback": "explanation of issues if any",
    "needs_refinement": true/false
}}
"""
    
    response = llm.invoke(validation_prompt)
    
    import json
    try:
        validation = json.loads(response.content)
    except:
        validation = {
            "is_valid": True,
            "confidence_score": 0.7,
            "feedback": "Could not validate",
            "needs_refinement": False
        }
    
    reasoning = f"Validation: confidence={validation['confidence_score']:.2f}, valid={validation['is_valid']}"
    
    return {
        "is_valid": validation["is_valid"],
        "confidence_score": validation["confidence_score"],
        "validation_feedback": validation["feedback"],
        "reasoning_trace": state["reasoning_trace"] + [reasoning]
    }
```

---

## 🔄 Step 7: Refinement Node

```python
def refine_answer(state: AgenticRAGState) -> Dict:
    """
    Refine answer based on validation feedback
    """
    draft_answer = state["draft_answer"]
    feedback = state["validation_feedback"]
    documents = state["documents"]
    
    refinement_prompt = f"""The initial answer needs improvement based on this feedback:

Feedback: {feedback}

Initial Answer: {draft_answer}

Available Context: {len(documents)} documents

Please provide a refined version that addresses the feedback while maintaining accuracy.

Refined Answer:"""
    
    response = llm.invoke(refinement_prompt)
    
    return {
        "draft_answer": response.content,
        "iteration_count": state.get("iteration_count", 0) + 1,
        "reasoning_trace": state["reasoning_trace"] + [f"Refined answer: {feedback}"]
    }
```

---

## 🧭 Step 8: Routing Functions

```python
def route_after_analysis(state: AgenticRAGState) -> str:
    """
    Decide next step after analysis
    """
    # Always proceed to planning
    return "plan"


def route_after_validation(state: AgenticRAGState) -> str:
    """
    Decide whether to refine or finalize
    """
    is_valid = state["is_valid"]
    confidence = state["confidence_score"]
    iterations = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)
    
    # Good enough?
    if is_valid and confidence > 0.8:
        return "finalize"
    
    # Too many attempts?
    if iterations >= max_iterations:
        return "finalize"  # Accept what we have
    
    # Try to improve
    if confidence < 0.6:
        return "retry_retrieval"  # Get different docs
    else:
        return "refine"  # Improve generation


def route_after_retrieval(state: AgenticRAGState) -> str:
    """
    Check if retrieval was successful
    """
    docs = state["documents"]
    attempts = state.get("retrieval_attempts", 0)
    max_attempts = state.get("max_retrieval_attempts", 3)
    
    if len(docs) > 0:
        return "generate"
    elif attempts < max_attempts:
        return "reformulate_query"
    else:
        return "no_docs_found"
```

---

## 🔗 Step 9: Build Agentic Graph

```python
# agentic_graph.py
from langgraph.graph import StateGraph, END
from agentic_state import AgenticRAGState
from agentic_nodes import (
    analyze_query,
    plan_strategy,
    adaptive_retrieve,
    generate_with_reasoning,
    validate_answer,
    refine_answer,
    route_after_validation,
    route_after_retrieval
)

def create_agentic_rag():
    """
    Create agentic RAG workflow with reasoning and self-correction
    """
    workflow = StateGraph(AgenticRAGState)
    
    # Add nodes
    workflow.add_node("analyze", analyze_query)
    workflow.add_node("plan", plan_strategy)
    workflow.add_node("retrieve", adaptive_retrieve)
    workflow.add_node("generate", generate_with_reasoning)
    workflow.add_node("validate", validate_answer)
    workflow.add_node("refine", refine_answer)
    workflow.add_node("finalize", finalize_response)
    
    # Entry point
    workflow.set_entry_point("analyze")
    
    # Fixed edges
    workflow.add_edge("analyze", "plan")
    workflow.add_edge("plan", "retrieve")
    
    # Conditional: after retrieval
    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "generate": "generate",
            "reformulate_query": "plan",
            "no_docs_found": "finalize"
        }
    )
    
    workflow.add_edge("generate", "validate")
    
    # Conditional: after validation
    workflow.add_conditional_edges(
        "validate",
        route_after_validation,
        {
            "finalize": "finalize",
            "refine": "refine",
            "retry_retrieval": "retrieve"
        }
    )
    
    # Refinement loop
    workflow.add_edge("refine", "validate")
    
    # End
    workflow.add_edge("finalize", END)
    
    return workflow.compile()


def finalize_response(state: AgenticRAGState) -> Dict:
    """
    Prepare final response with reasoning trace
    """
    answer = state["draft_answer"]
    confidence = state["confidence_score"]
    reasoning = state["reasoning_trace"]
    
    # Add confidence indicator
    if confidence < 0.6:
        confidence_note = "\n\n*Note: I have low confidence in this answer. Please verify.*"
    elif confidence < 0.8:
        confidence_note = "\n\n*Note: This answer is based on available information but may not be complete.*"
    else:
        confidence_note = ""
    
    final_answer = answer + confidence_note
    
    # Add reasoning trace for transparency
    reasoning_summary = "\n\n---\nReasoning Process:\n" + "\n".join([
        f"{i+1}. {step}" for i, step in enumerate(reasoning)
    ])
    
    return {
        "final_answer": final_answer,
        "reasoning_trace": reasoning,
        # Optionally include reasoning in response for debugging
        # "final_answer": final_answer + reasoning_summary
    }


# Create the agent
agentic_rag = create_agentic_rag()
```

---

## 🚀 Step 10: Run the Agentic System

```python
# run_agentic_rag.py
from agentic_graph import agentic_rag

def query_agentic_rag(question: str, verbose: bool = True):
    """
    Query the agentic RAG system
    """
    initial_state = {
        "query": question,
        "original_query": question,
        "query_type": "factual",
        "complexity": "simple",
        "required_steps": [],
        "retrieval_strategy": "",
        "should_decompose": False,
        "sub_queries": [],
        "documents": [],
        "retrieval_attempts": 0,
        "max_retrieval_attempts": 3,
        "draft_answer": "",
        "final_answer": "",
        "is_valid": False,
        "validation_feedback": "",
        "confidence_score": 0.0,
        "iteration_count": 0,
        "max_iterations": 3,
        "messages": [],
        "reasoning_trace": []
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Query: {question}")
        print(f"{'='*60}\n")
        print("Processing with agentic reasoning...\n")
    
    # Stream the execution
    for output in agentic_rag.stream(initial_state):
        if verbose:
            node_name = list(output.keys())[0]
            print(f"✓ {node_name.upper()}")
    
    # Get final result
    result = agentic_rag.invoke(initial_state)
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Final Answer:")
        print(result["final_answer"])
        print(f"\n{'='*60}")
        print(f"Confidence: {result['confidence_score']:.2%}")
        print(f"Iterations: {result['iteration_count']}")
        print(f"Documents used: {len(result['documents'])}")
        print(f"\nReasoning Trace:")
        for i, step in enumerate(result["reasoning_trace"], 1):
            print(f"  {i}. {step}")
        print(f"{'='*60}\n")
    
    return result


# Example usage
if __name__ == "__main__":
    # Simple query
    query_agentic_rag("What is LangGraph?")
    
    # Complex comparative query
    query_agentic_rag("Compare LangGraph and LangChain. Which should I use?")
    
    # Procedural query
    query_agentic_rag("How do I build a RAG system step by step?")
```

---

## 📊 Comparison: Basic vs Agentic

```python
# comparison_demo.py
from rag_graph import rag_app  # Basic RAG from Module 06
from agentic_graph import agentic_rag

def compare_systems(question: str):
    """
    Compare basic and agentic RAG responses
    """
    print(f"\nQUESTION: {question}\n")
    print("="*60)
    
    # Basic RAG
    print("\nBASIC RAG:")
    print("-"*60)
    basic_result = rag_app.invoke({
        "query": question,
        "documents": [],
        "answer": ""
    })
    print(basic_result["answer"][:200] + "...")
    
    # Agentic RAG
    print("\n\nAGENTIC RAG:")
    print("-"*60)
    agentic_result = agentic_rag.invoke({
        "query": question,
        # ... (full state as above)
    })
    print(agentic_result["final_answer"][:200] + "...")
    print(f"\nConfidence: {agentic_result['confidence_score']:.0%}")
    print(f"Reasoning steps: {len(agentic_result['reasoning_trace'])}")


# Try it
compare_systems("Compare Python and JavaScript for web development")
```

---

## 🎯 Key Agentic Patterns Demonstrated

### 1. **ReAct Pattern** ✅
```
Thought (Analysis) → Action (Retrieve) → Observation (Validate) → Thought (Refine) → ...
```

### 2. **Self-Correction** ✅
```
Generate → Validate → (If poor) → Refine → Validate → ...
```

### 3. **Adaptive Strategy** ✅
```
Analyze query type → Choose appropriate retrieval strategy
```

### 4. **Transparency** ✅
```
Track reasoning_trace throughout execution
```

---

## 📝 Revision Summary

### What Makes It Agentic?

1. **Query Analysis**: Understands what's being asked
2. **Strategic Planning**: Chooses the right approach
3. **Adaptive Retrieval**: Different strategies for different queries
4. **Self-Validation**: Checks its own work
5. **Iterative Refinement**: Improves until good enough
6. **Reasoning Transparency**: Explains its decisions
7. **Confidence Awareness**: Knows when it doesn't know

### Flow Differences

**Basic RAG**: One-way pipeline  
**Agentic RAG**: Feedback loops, decisions, retries

---

## ❓ Quiz

### Question 1
What's the main benefit of query analysis?
<details>
<summary>Answer</summary>
Query analysis allows the system to choose the most appropriate strategy for each query type (factual, comparative, procedural), leading to better retrieval and generation quality.
</details>

### Question 2
How does self-validation improve the system?
<details>
<summary>Answer</summary>
Self-validation creates a feedback loop where the system checks if its answer meets quality criteria. If not, it can refine or retrieve different information, preventing low-quality outputs from reaching the user.
</details>

---

## 🚀 Next Module

**Next**: [08 - Tools, Retrievers & Memory](../08-tools-retrievers-memory/README.md)

Extend your agentic RAG with external tools and persistent memory!

---

*Module 07 - Updated October 2025*
