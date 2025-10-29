# Module 05: LangGraph Core Components

## 🎯 Learning Objectives

By the end of this module, you will:
- Master the four core components: Nodes, Edges, State, and Control Flow
- Write effective node functions
- Implement conditional routing
- Design state schemas
- Understand state reducers and annotations
- Build complex graphs with confidence

---

## 🧩 The Four Core Components

```
┌─────────────────────────────────────────┐
│   LANGGRAPH CORE COMPONENTS             │
├─────────────────────────────────────────┤
│                                         │
│  1. STATE      - What data flows        │
│  2. NODES      - What work gets done    │
│  3. EDGES      - How nodes connect      │
│  4. CONTROL    - How execution flows    │
│                                         │
└─────────────────────────────────────────┘
```

---

## 1️⃣ STATE: The Graph's Memory

### State Definition

State is a **typed dictionary** that flows through your graph:

```python
from typing import TypedDict, List, Annotated
from langgraph.graph import add_messages

class AgentState(TypedDict):
    """State schema for our agent"""
    
    # Required fields
    messages: Annotated[List[dict], add_messages]
    
    # Optional fields
    documents: List[str]
    current_step: str
    iteration_count: int
    confidence_score: float
```

### State Annotations

Control **how** state updates merge:

```python
from typing import Annotated
from operator import add

class State(TypedDict):
    # Default: Replace value
    counter: int
    
    # Custom: Add to existing
    total: Annotated[int, add]
    
    # Custom: Append to list
    messages: Annotated[List, add_messages]
```

**Examples**:
```python
# REPLACE (default)
state = {"counter": 5}
update = {"counter": 10}
result = {"counter": 10}  # Replaced

# ADD
state = {"total": 5}
update = {"total": 10}
result = {"total": 15}  # 5 + 10

# ADD_MESSAGES
state = {"messages": [msg1, msg2]}
update = {"messages": [msg3]}
result = {"messages": [msg1, msg2, msg3]}  # Appended
```

### Custom Reducers

```python
from typing import Annotated

def merge_unique(existing: List, new: List) -> List:
    """Combine lists, removing duplicates"""
    return list(set(existing + new))

class State(TypedDict):
    tags: Annotated[List[str], merge_unique]

# Usage
state = {"tags": ["python", "ai"]}
update = {"tags": ["ai", "langgraph"]}
result = {"tags": ["python", "ai", "langgraph"]}  # Deduplicated
```

---

## 2️⃣ NODES: Units of Work

### Node Anatomy

A node is a **function** that:
1. Receives current state
2. Performs work
3. Returns state update

```python
def my_node(state: State) -> State:
    """
    A node function
    
    Args:
        state: Current graph state
        
    Returns:
        Dictionary with state updates
    """
    # 1. Read from state
    current_value = state["some_field"]
    
    # 2. Do work
    result = perform_computation(current_value)
    
    # 3. Return updates
    return {
        "some_field": result,
        "another_field": "updated"
    }
```

### Node Best Practices

**✅ DO**:
```python
def good_node(state: State) -> State:
    # Single responsibility
    retrieved_docs = retrieve(state["query"])
    
    # Clear return
    return {"documents": retrieved_docs}
```

**❌ DON'T**:
```python
def bad_node(state: State) -> State:
    # Too many responsibilities
    docs = retrieve(state["query"])
    answer = generate(docs)
    verified = verify(answer)
    logged = log_result(verified)
    
    # Unclear what changed
    return state  # ← What was updated?
```

### Common Node Patterns

**Pattern 1: Retriever Node**
```python
def retrieve_documents(state: State) -> State:
    """Retrieve relevant documents"""
    query = state["query"]
    
    docs = vector_store.similarity_search(
        query,
        k=5
    )
    
    return {"documents": docs}
```

**Pattern 2: LLM Node**
```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4")

def generate_answer(state: State) -> State:
    """Generate answer using LLM"""
    
    # Build prompt
    context = "\n\n".join(state["documents"])
    prompt = f"""
    Context: {context}
    
    Question: {state["query"]}
    
    Answer:
    """
    
    # Generate
    response = llm.invoke(prompt)
    
    return {"answer": response.content}
```

**Pattern 3: Validator Node**
```python
def validate_answer(state: State) -> State:
    """Check if answer is sufficient"""
    
    answer = state["answer"]
    documents = state["documents"]
    
    # Simple validation
    is_valid = len(answer) > 50 and len(documents) > 0
    confidence = 0.9 if is_valid else 0.3
    
    return {
        "is_valid": is_valid,
        "confidence": confidence
    }
```

**Pattern 4: Tool-Using Node**
```python
def calculate_result(state: State) -> State:
    """Use a tool to perform calculation"""
    
    expression = state["math_expression"]
    
    # Use Python's eval (with safety checks in production!)
    try:
        result = eval(expression)
        error = None
    except Exception as e:
        result = None
        error = str(e)
    
    return {
        "calculation_result": result,
        "calculation_error": error
    }
```

---

## 3️⃣ EDGES: Connecting Nodes

### Edge Types

**1. Normal Edge (Fixed Path)**
```python
# Always go from A to B
graph.add_edge("node_a", "node_b")

A ──→ B
```

**2. Conditional Edge (Decision Point)**
```python
# Go to different nodes based on condition
graph.add_conditional_edges(
    "node_a",
    routing_function,
    {
        "path1": "node_b",
        "path2": "node_c"
    }
)

       ┌─→ B (if path1)
   A ──┤
       └─→ C (if path2)
```

**3. Entry Point**
```python
# Where graph starts
graph.set_entry_point("start_node")

START ──→ start_node
```

**4. Finish Point**
```python
from langgraph.graph import END

# End execution
graph.add_edge("final_node", END)

final_node ──→ END
```

### Conditional Routing

**Basic Router**:
```python
def route_based_on_confidence(state: State) -> str:
    """Route based on confidence score"""
    
    if state["confidence"] > 0.8:
        return "high_confidence"
    elif state["confidence"] > 0.5:
        return "medium_confidence"
    else:
        return "low_confidence"

# Use in graph
graph.add_conditional_edges(
    "validator",
    route_based_on_confidence,
    {
        "high_confidence": "finalize",
        "medium_confidence": "refine",
        "low_confidence": "retry"
    }
)
```

**Multi-Condition Router**:
```python
def complex_router(state: State) -> str:
    """Route based on multiple factors"""
    
    # Check multiple conditions
    has_docs = len(state["documents"]) > 0
    is_confident = state["confidence"] > 0.7
    attempts = state["retry_count"]
    
    if has_docs and is_confident:
        return "success"
    elif attempts < 3:
        return "retry"
    else:
        return "fallback"
```

---

## 4️⃣ CONTROL FLOW: Orchestrating Execution

### Linear Flow

```python
from langgraph.graph import StateGraph, END

graph = StateGraph(State)

# Linear pipeline
graph.add_node("step1", step1_func)
graph.add_node("step2", step2_func)
graph.add_node("step3", step3_func)

graph.set_entry_point("step1")
graph.add_edge("step1", "step2")
graph.add_edge("step2", "step3")
graph.add_edge("step3", END)

# Flow: step1 → step2 → step3 → END
```

### Branching Flow

```python
def decide_path(state: State) -> str:
    if state["query_type"] == "factual":
        return "fact_lookup"
    else:
        return "reasoning"

graph.add_node("classifier", classify)
graph.add_node("fact_lookup", lookup)
graph.add_node("reasoning", reason)
graph.add_node("respond", respond)

graph.set_entry_point("classifier")

graph.add_conditional_edges(
    "classifier",
    decide_path,
    {
        "fact_lookup": "fact_lookup",
        "reasoning": "reasoning"
    }
)

graph.add_edge("fact_lookup", "respond")
graph.add_edge("reasoning", "respond")
graph.add_edge("respond", END)

#        ┌─→ fact_lookup ─┐
# class ─┤               ├─→ respond → END
#        └─→ reasoning ──┘
```

### Looping Flow

```python
def should_continue(state: State) -> str:
    if state["is_valid"]:
        return "done"
    elif state["attempts"] < 3:
        return "retry"
    else:
        return "give_up"

graph.add_node("generate", generate)
graph.add_node("validate", validate)
graph.add_node("finalize", finalize)

graph.set_entry_point("generate")
graph.add_edge("generate", "validate")

graph.add_conditional_edges(
    "validate",
    should_continue,
    {
        "done": "finalize",
        "retry": "generate",  # Loop back!
        "give_up": END
    }
)

graph.add_edge("finalize", END)

# Flow with loop:
# generate → validate ┐
#    ↑          ↓     │
#    └────retry─┘     │
#                done ↓
#              finalize → END
```

### Parallel Execution (Conceptual)

```python
# While LangGraph executes sequentially,
# you can design parallel-like patterns:

graph.add_node("start", start)
graph.add_node("task_a", task_a)
graph.add_node("task_b", task_b)
graph.add_node("combine", combine)

graph.set_entry_point("start")

# Both tasks run (sequentially in implementation,
# but conceptually parallel)
graph.add_edge("start", "task_a")
graph.add_edge("start", "task_b")

# Combine results
graph.add_edge("task_a", "combine")
graph.add_edge("task_b", "combine")
graph.add_edge("combine", END)
```

---

## 🎯 Complete Example: Agentic RAG Component

Let's build a self-correcting RAG system:

```python
from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, END, add_messages

# 1. DEFINE STATE
class RAGState(TypedDict):
    query: str
    documents: List[str]
    answer: str
    is_valid: bool
    attempts: int
    messages: Annotated[List, add_messages]

# 2. DEFINE NODES
def retrieve(state: RAGState) -> RAGState:
    """Retrieve relevant documents"""
    # Simulate retrieval
    docs = [
        f"Document about {state['query']} - piece 1",
        f"Document about {state['query']} - piece 2"
    ]
    return {"documents": docs}

def generate(state: RAGState) -> RAGState:
    """Generate answer from documents"""
    context = "\n".join(state["documents"])
    
    # Simulate LLM generation
    answer = f"Based on the context, here's the answer to '{state['query']}': {context}"
    
    return {
        "answer": answer,
        "attempts": state.get("attempts", 0) + 1
    }

def validate(state: RAGState) -> RAGState:
    """Validate the answer"""
    # Simple validation: check if answer mentions query
    is_valid = state["query"].lower() in state["answer"].lower()
    
    return {"is_valid": is_valid}

def refine_query(state: RAGState) -> RAGState:
    """Refine query for retry"""
    refined = f"{state['query']} (attempt {state['attempts']})"
    return {"query": refined}

# 3. DEFINE ROUTER
def should_continue(state: RAGState) -> str:
    if state["is_valid"]:
        return "valid"
    elif state["attempts"] < 3:
        return "retry"
    else:
        return "fail"

# 4. BUILD GRAPH
graph = StateGraph(RAGState)

# Add nodes
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.add_node("validate", validate)
graph.add_node("refine", refine_query)

# Set entry
graph.set_entry_point("retrieve")

# Add edges
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", "validate")

# Conditional routing
graph.add_conditional_edges(
    "validate",
    should_continue,
    {
        "valid": END,
        "retry": "refine",
        "fail": END
    }
)

# Loop back
graph.add_edge("refine", "retrieve")

# 5. COMPILE
app = graph.compile()

# 6. RUN
result = app.invoke({
    "query": "What is LangGraph?",
    "documents": [],
    "answer": "",
    "is_valid": False,
    "attempts": 0,
    "messages": []
})

print(f"Final answer: {result['answer']}")
print(f"Attempts: {result['attempts']}")
print(f"Valid: {result['is_valid']}")
```

**Flow Diagram**:
```
retrieve → generate → validate ┐
   ↑                     ↓     │
   └─── refine ←──retry─┘      │
                         valid ↓
                         END
```

---

## 🎨 Advanced Patterns

### Pattern 1: Multi-Agent Collaboration

```python
class MultiAgentState(TypedDict):
    task: str
    specialist_1_output: str
    specialist_2_output: str
    final_output: str

def specialist_1(state):
    # Agent 1 handles technical aspects
    return {"specialist_1_output": f"Technical analysis of {state['task']}"}

def specialist_2(state):
    # Agent 2 handles business aspects
    return {"specialist_2_output": f"Business analysis of {state['task']}"}

def synthesizer(state):
    # Combine both perspectives
    combined = f"Technical: {state['specialist_1_output']}\n" \
               f"Business: {state['specialist_2_output']}"
    return {"final_output": combined}

graph.add_node("spec1", specialist_1)
graph.add_node("spec2", specialist_2)
graph.add_node("synth", synthesizer)

graph.set_entry_point("spec1")
graph.add_edge("spec1", "spec2")
graph.add_edge("spec2", "synth")
graph.add_edge("synth", END)
```

### Pattern 2: Human-in-the-Loop

```python
def needs_approval(state) -> str:
    if state["confidence"] < 0.9:
        return "ask_human"
    return "proceed"

def ask_human_approval(state):
    # In production, this would pause for human input
    print(f"Proposed answer: {state['answer']}")
    # approval = input("Approve? (y/n): ")
    approval = "y"  # Simulated
    return {"approved": approval == "y"}

graph.add_conditional_edges(
    "generate",
    needs_approval,
    {
        "ask_human": "human_approval",
        "proceed": END
    }
)

graph.add_node("human_approval", ask_human_approval)
```

### Pattern 3: Error Handling

```python
def safe_node(state: State) -> State:
    try:
        result = risky_operation(state)
        return {
            "result": result,
            "error": None
        }
    except Exception as e:
        return {
            "result": None,
            "error": str(e)
        }

def error_router(state: State) -> str:
    if state.get("error"):
        return "handle_error"
    return "continue"

graph.add_conditional_edges(
    "risky_node",
    error_router,
    {
        "handle_error": "error_handler",
        "continue": "next_step"
    }
)
```

---

## 🎯 Practical Exercises

### Exercise 1: Build a Query Classifier

Create a graph that:
1. Takes a user query
2. Classifies it as: "question", "command", or "statement"
3. Routes to appropriate handler
4. Returns formatted response

<details>
<summary>Solution</summary>

```python
from typing import TypedDict
from langgraph.graph import StateGraph, END

class QueryState(TypedDict):
    query: str
    query_type: str
    response: str

def classify(state):
    query = state["query"].lower()
    if "?" in query or query.startswith("what") or query.startswith("how"):
        qtype = "question"
    elif query.startswith("show") or query.startswith("create"):
        qtype = "command"
    else:
        qtype = "statement"
    return {"query_type": qtype}

def handle_question(state):
    return {"response": f"Answering question: {state['query']}"}

def handle_command(state):
    return {"response": f"Executing command: {state['query']}"}

def handle_statement(state):
    return {"response": f"Acknowledging: {state['query']}"}

def route_query(state):
    return state["query_type"]

graph = StateGraph(QueryState)
graph.add_node("classify", classify)
graph.add_node("question", handle_question)
graph.add_node("command", handle_command)
graph.add_node("statement", handle_statement)

graph.set_entry_point("classify")
graph.add_conditional_edges(
    "classify",
    route_query,
    {
        "question": "question",
        "command": "command",
        "statement": "statement"
    }
)

graph.add_edge("question", END)
graph.add_edge("command", END)
graph.add_edge("statement", END)

app = graph.compile()

# Test
print(app.invoke({"query": "What is Python?"}))
print(app.invoke({"query": "Show me the data"}))
print(app.invoke({"query": "Python is great"}))
```
</details>

### Exercise 2: Implement Retry Logic

Create a node that:
- Tries an operation
- If it fails, retries up to 3 times
- Uses exponential backoff
- Returns success or failure

<details>
<summary>Hint</summary>

Track `attempts` in state, use conditional edge to loop back, add delay between attempts.
</details>

---

## 📝 Revision Summary

### The 4 Core Components

1. **STATE**: Typed dictionary that flows through graph
   - Use TypedDict for schema
   - Annotations for merge behavior
   - Custom reducers for complex merging

2. **NODES**: Functions that do work
   - Receive state, return updates
   - Single responsibility
   - Can call LLMs, tools, APIs

3. **EDGES**: Connections between nodes
   - Normal: Fixed path
   - Conditional: Decision-based routing
   - Entry/Exit points

4. **CONTROL FLOW**: How execution proceeds
   - Linear pipelines
   - Branching decisions
   - Loops and cycles
   - Error handling

### Best Practices

✅ Type your state clearly  
✅ Keep nodes focused and simple  
✅ Use descriptive node names  
✅ Handle errors gracefully  
✅ Log state changes for debugging  
✅ Test nodes independently  

---

## ❓ Quiz Questions

### Question 1
What's the difference between a normal edge and a conditional edge?
<details>
<summary>Answer</summary>
A normal edge always follows the same path (A→B), while a conditional edge uses a routing function to decide which of multiple possible next nodes to execute based on the current state.
</details>

### Question 2
How does state merging work with the `add_messages` annotation?
<details>
<summary>Answer</summary>
The `add_messages` annotation appends new messages to the existing list rather than replacing it, making it ideal for maintaining conversation history.
</details>

### Question 3
Can a node modify state that wasn't in its return dictionary?
<details>
<summary>Answer</summary>
No. Nodes can only update state fields that they explicitly return in their output dictionary. Fields not mentioned remain unchanged.
</details>

### Question 4
Why might you want a cycle in your graph?
<details>
<summary>Answer</summary>
Cycles enable iterative refinement, self-correction loops, retry logic, and patterns like ReAct where the agent repeatedly thinks and acts until a goal is met.
</details>

### Question 5
What's a state reducer and when would you use a custom one?
<details>
<summary>Answer</summary>
A state reducer determines how new values merge with existing state values. You'd use a custom reducer when you need special merging logic, like deduplicating lists, combining scores, or maintaining sorted collections.
</details>

---

## 🚀 Next Steps

You now master LangGraph's core components!

**Next Module**: [06 - Building a Basic RAG Workflow](../06-basic-rag-workflow/README.md)

Put it all together to build your first complete RAG system with LangGraph!

---

## 📚 Additional Resources

- [LangGraph State Management](https://langchain-ai.github.io/langgraph/concepts/state/)
- [Node Patterns](./concepts/node-patterns.md)
- [Routing Strategies](./concepts/routing-strategies.md)
- [Error Handling Guide](./concepts/error-handling.md)

---

**Ready to build your first RAG workflow?** Continue to Module 06! 🚀

*Module 05 - Updated October 2025*
