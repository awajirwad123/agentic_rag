# Module 04: LangGraph Overview

## 🎯 Learning Objectives

By the end of this module, you will:
- Understand what LangGraph is and why it exists
- Recognize how LangGraph differs from LangChain
- Identify when to use LangGraph vs other frameworks
- Understand the graph-based execution model
- Grasp the philosophy behind LangGraph's design

---

## 🌟 What is LangGraph?

### The Simple Definition

**LangGraph** is a framework for building **stateful, multi-actor applications** with LLMs, using **graph-based orchestration**.

```
Traditional Flow (Linear):
A → B → C → D → Output

LangGraph (Graph-based):
        ┌─→ B ─┐
   A ───┤      ├─→ D → Output
        └─→ C ─┘
         ↑    ↓
        (Cycles allowed!)
```

### The Problem LangGraph Solves

Most AI frameworks are designed for **linear pipelines**:
```python
# Traditional approach
result = step1(input)
result = step2(result)
result = step3(result)
return result
```

But **agentic systems** need:
- ❌ Non-linear flows (decisions, branches, loops)
- ❌ State management across steps
- ❌ Conditional execution
- ❌ Ability to backtrack and retry
- ❌ Complex control flow

**LangGraph** enables all of this! ✅

---

## 🆚 LangGraph vs LangChain

### The Evolution

```
TIMELINE:
2022: LangChain → Chain-based, linear workflows
2023: LangChain Agents → Basic agent capabilities
2024: LangGraph → Full graph-based orchestration

LangChain  = Building blocks (LLMs, prompts, tools)
LangGraph  = Orchestration layer (how they work together)
```

### Key Differences

| Aspect | LangChain | LangGraph |
|--------|-----------|-----------|
| **Execution Model** | Sequential chains | Directed graphs |
| **Control Flow** | Linear | Conditional branching |
| **State** | Implicit | Explicit, typed |
| **Cycles** | Not supported | Supported |
| **Determinism** | Hard to test | Reproducible |
| **Complexity** | Simple → Medium | Medium → Complex |
| **Use Case** | Basic Q&A, RAG | Agentic systems, workflows |

### When to Use Which?

**Use LangChain when**:
- Simple, linear workflows
- Basic RAG or chat applications
- Quick prototypes
- Learning fundamentals

**Use LangGraph when**:
- Complex decision-making needed
- Multi-step reasoning required
- State management is critical
- Need loops and conditionals
- Building production agentic systems

---

## 🏗️ Core Philosophy

### 1. **Graphs Over Chains**

**Why Graphs?**

Real-world AI workflows are rarely linear:

```python
# Example: Customer Support Agent

                    START
                      ↓
              [Classify Intent]
                      ↓
        ┌─────────────┼─────────────┐
        ↓             ↓             ↓
   [Order         [Technical    [General
    Issue]         Issue]         Info]
        ↓             ↓             ↓
   [Check        [Search        [Search
    Status]       Docs]          FAQ]
        ↓             ↓             ↓
        └─────────────┼─────────────┘
                      ↓
            [Generate Response]
                      ↓
            [User Satisfied?]
                      ↓
                ┌─────┴─────┐
              YES           NO
                ↓             ↓
              END      [Escalate to Human]
                            ↓
                          END
```

This is a **graph**, not a chain!

### 2. **Explicit State**

LangGraph makes state **first-class**:

```python
# State is explicitly defined
class ConversationState(TypedDict):
    messages: List[Message]
    user_intent: str
    retrieved_docs: List[Document]
    confidence: float
    next_action: str

# Every node can read and update state
def my_node(state: ConversationState) -> ConversationState:
    # Read state
    intent = state["user_intent"]
    
    # Do work
    docs = retrieve(intent)
    
    # Update state
    return {
        **state,
        "retrieved_docs": docs,
        "confidence": 0.95
    }
```

### 3. **Controllable Execution**

You define exactly how the graph executes:

```python
# Conditional routing
def route_query(state):
    if state["confidence"] > 0.8:
        return "generate_answer"
    else:
        return "ask_clarification"

graph.add_conditional_edges(
    "analyze_query",
    route_query,
    {
        "generate_answer": "answer_node",
        "ask_clarification": "clarify_node"
    }
)
```

---

## 🎨 The Graph Mental Model

### Nodes and Edges

```
NODE = A unit of work (function)
EDGE = Connection between nodes (control flow)

┌──────────┐
│   NODE   │  ← Executes some logic
│  (func)  │  ← Updates state
└────┬─────┘
     │ EDGE  ← Defines what happens next
     ↓
┌──────────┐
│   NODE   │
└──────────┘
```

### Types of Edges

**1. Normal Edge (Always follows)**
```python
graph.add_edge("A", "B")  # A always goes to B

A → B
```

**2. Conditional Edge (Decision point)**
```python
graph.add_conditional_edges(
    "A",
    decision_function,
    {
        "option1": "B",
        "option2": "C"
    }
)

        ┌→ B
    A ──┤
        └→ C
```

**3. Entry Point**
```python
graph.set_entry_point("START")  # Where graph begins

START → ...
```

**4. End Node**
```python
graph.add_node("END", end_node)

... → END
```

---

## 🔄 State Management

### The State Object

State is the **memory** of your graph:

```python
from typing import TypedDict, List, Annotated
from langgraph.graph import add_messages

class AgentState(TypedDict):
    # Conversation history
    messages: Annotated[List, add_messages]
    
    # Retrieved documents
    documents: List[Document]
    
    # Current step
    current_step: int
    
    # Intermediate results
    query_reformulation: str
    
    # Metadata
    total_retrieval_attempts: int
```

### State Updates

Nodes can update state in different ways:

```python
# Option 1: Return partial update (merge)
def node1(state):
    return {"current_step": state["current_step"] + 1}

# Option 2: Return full new state
def node2(state):
    new_state = state.copy()
    new_state["documents"] = retrieve_docs()
    return new_state
```

### State Reducers

Control **how** state updates merge:

```python
# Default: Replace
state["count"] = 5

# Custom: Append to list
from langgraph.graph import add_messages
state["messages"] = add_messages(
    state["messages"],
    new_message
)

# Custom reducer
def merge_documents(existing, new):
    """Custom logic to combine document lists"""
    return list(set(existing + new))  # Deduplicate
```

---

## 🌊 Execution Flow

### How Graphs Execute

```python
# 1. Initialize state
initial_state = {
    "messages": [user_message],
    "documents": []
}

# 2. Run the graph
for output in graph.stream(initial_state):
    # Graph executes nodes in order
    # Each node updates state
    # Conditional edges determine next node
    print(output)

# 3. Get final state
final_state = graph.get_state()
```

### Streaming vs Batch

```python
# STREAMING: Get updates as they happen
for chunk in graph.stream(initial_state):
    print(f"Update: {chunk}")

# BATCH: Get final result only
final_result = graph.invoke(initial_state)
```

### Checkpointing

Save state at any point:

```python
# Enable checkpointing
from langgraph.checkpoint import MemorySaver

checkpointer = MemorySaver()
graph = create_graph(checkpointer=checkpointer)

# Run with checkpointing
config = {"configurable": {"thread_id": "conversation_1"}}
result = graph.invoke(state, config)

# Resume from checkpoint
resumed_result = graph.invoke(
    new_state,
    config  # Same thread_id
)
```

---

## 🎯 Simple Example

Let's build a basic graph:

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

# 1. Define state
class State(TypedDict):
    message: str
    count: int

# 2. Define nodes
def node_a(state: State) -> State:
    print(f"Node A: {state['message']}")
    return {"count": state["count"] + 1}

def node_b(state: State) -> State:
    print(f"Node B: Count is {state['count']}")
    return {"message": "Processed!"}

# 3. Build graph
graph = StateGraph(State)

# 4. Add nodes
graph.add_node("a", node_a)
graph.add_node("b", node_b)

# 5. Add edges
graph.set_entry_point("a")
graph.add_edge("a", "b")
graph.add_edge("b", END)

# 6. Compile
app = graph.compile()

# 7. Run
result = app.invoke({
    "message": "Hello!",
    "count": 0
})

print(result)
# Output: {"message": "Processed!", "count": 1}
```

---

## 🔀 Conditional Routing Example

```python
from langgraph.graph import StateGraph, END

class RouterState(TypedDict):
    query: str
    query_type: str
    result: str

# Classifier node
def classify_query(state: RouterState):
    query = state["query"]
    
    if "?" in query:
        query_type = "question"
    elif "compare" in query.lower():
        query_type = "comparison"
    else:
        query_type = "statement"
    
    return {"query_type": query_type}

# Handler nodes
def handle_question(state: RouterState):
    return {"result": f"Answering: {state['query']}"}

def handle_comparison(state: RouterState):
    return {"result": f"Comparing: {state['query']}"}

def handle_statement(state: RouterState):
    return {"result": f"Acknowledging: {state['query']}"}

# Router function
def route_query(state: RouterState):
    return state["query_type"]

# Build graph
graph = StateGraph(RouterState)

graph.add_node("classify", classify_query)
graph.add_node("question", handle_question)
graph.add_node("comparison", handle_comparison)
graph.add_node("statement", handle_statement)

graph.set_entry_point("classify")

# Conditional edges based on query type
graph.add_conditional_edges(
    "classify",
    route_query,
    {
        "question": "question",
        "comparison": "comparison",
        "statement": "statement"
    }
)

graph.add_edge("question", END)
graph.add_edge("comparison", END)
graph.add_edge("statement", END)

app = graph.compile()

# Test
print(app.invoke({"query": "What is Python?"}))
# Routes to question handler

print(app.invoke({"query": "Compare Java and Python"}))
# Routes to comparison handler
```

---

## 🔁 Cycles and Loops

Unlike chains, graphs can have cycles!

```python
from langgraph.graph import StateGraph, END

class LoopState(TypedDict):
    count: int
    max_iterations: int

def increment(state: LoopState):
    return {"count": state["count"] + 1}

def should_continue(state: LoopState):
    if state["count"] < state["max_iterations"]:
        return "continue"
    else:
        return "end"

graph = StateGraph(LoopState)
graph.add_node("increment", increment)

graph.set_entry_point("increment")

graph.add_conditional_edges(
    "increment",
    should_continue,
    {
        "continue": "increment",  # Loop back!
        "end": END
    }
)

app = graph.compile()

result = app.invoke({
    "count": 0,
    "max_iterations": 5
})

print(result["count"])  # Output: 5
```

---

## 💡 Why LangGraph for Agentic RAG?

### Perfect Match for Agentic Patterns

**1. ReAct Pattern**
```
Thought → Action → Observation → Thought → ...

Perfect for graphs with cycles!
```

**2. Plan-and-Execute**
```
Plan → Execute Step 1 → Execute Step 2 → ... → Verify

Natural graph structure!
```

**3. Self-Reflection**
```
Generate → Evaluate → (If bad) Regenerate → ...

Easy with conditional edges!
```

### Built-in Features for RAG

- ✅ **State persistence**: Keep retrieved docs across steps
- ✅ **Branching**: Different retrieval strategies
- ✅ **Loops**: Iterative refinement
- ✅ **Checkpointing**: Resume long-running tasks
- ✅ **Streaming**: Real-time updates
- ✅ **Human-in-the-loop**: Pause for user input

---

## 📊 LangGraph Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  LANGGRAPH FRAMEWORK                    │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────────────────────────────────────────┐      │
│  │         StateGraph Definition                │      │
│  │  ┌────────┐  ┌────────┐  ┌────────┐          │      │
│  │  │ Node A │→ │ Node B │→ │ Node C │          │      │
│  │  └────────┘  └───┬────┘  └────────┘          │      │
│  │                  │                            │      │
│  │                  ↓ (conditional)              │      │
│  │              ┌────────┐                       │      │
│  │              │ Node D │                       │      │
│  │              └────────┘                       │      │
│  └──────────────────────────────────────────────┘      │
│                      ↓                                  │
│            ┌──────────────────┐                         │
│            │    Compilation   │                         │
│            │  (Graph → App)   │                         │
│            └─────────┬────────┘                         │
│                      ↓                                  │
│         ┌────────────────────────┐                      │
│         │   Runnable Graph App   │                      │
│         ├────────────────────────┤                      │
│         │ • invoke()             │                      │
│         │ • stream()             │                      │
│         │ • checkpointing        │                      │
│         │ • state management     │                      │
│         └────────────────────────┘                      │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 🎯 Practical Exercise: Understanding Graphs

### Exercise 1: Trace Execution

Given this graph:
```python
graph.add_edge("start", "A")
graph.add_conditional_edges("A", router, {"x": "B", "y": "C"})
graph.add_edge("B", "D")
graph.add_edge("C", "D")
graph.add_edge("D", END)
```

Draw the graph and trace execution for:
1. When router returns "x"
2. When router returns "y"

<details>
<summary>Answer</summary>

```
Graph Structure:
        start
          ↓
          A
         ↗ ↘
       (x) (y)
       ↙     ↘
      B       C
       ↘     ↙
         D
         ↓
        END

Execution 1 (router returns "x"):
start → A → B → D → END

Execution 2 (router returns "y"):
start → A → C → D → END
```
</details>

### Exercise 2: Design a Graph

**Task**: Design a graph for this workflow:

```
1. User asks a question
2. Classify if it's technical or general
3. If technical: Search technical docs
4. If general: Search FAQ
5. Generate answer
6. If confidence < 0.7: Ask for clarification
7. Return result
```

<details>
<summary>Sample Solution</summary>

```python
# Nodes:
- classify_query
- search_technical
- search_faq  
- generate_answer
- ask_clarification

# Edges:
start → classify_query

classify_query → (conditional)
  - "technical" → search_technical
  - "general" → search_faq

search_technical → generate_answer
search_faq → generate_answer

generate_answer → (conditional)
  - confidence < 0.7 → ask_clarification
  - confidence >= 0.7 → END

ask_clarification → END
```
</details>

---

## 🧠 Mental Models

### The State Machine Analogy

```
LangGraph = Advanced State Machine

State:     Current data
Nodes:     State transitions
Edges:     Transition rules
Execution: State machine runtime
```

### The Workflow Engine Analogy

```
LangGraph = Workflow Orchestrator (like Airflow, but for AI)

Nodes:      Tasks
Edges:      Dependencies
State:      Shared context
Graph:      DAG (Directed Acyclic Graph) or cyclic
```

---

## 📝 Revision Summary

### Key Concepts

- **LangGraph** = Framework for stateful, graph-based LLM applications
- **Graphs > Chains** for complex, non-linear workflows
- **Explicit State** makes systems predictable and testable
- **Nodes** = Units of work (functions)
- **Edges** = Control flow (normal, conditional, cycles)
- **Compilation** = Graph → Runnable application

### Why LangGraph?

✅ Complex control flow (branches, loops)  
✅ Explicit state management  
✅ Deterministic execution  
✅ Checkpointing and persistence  
✅ Perfect for agentic systems  
✅ Production-ready  

### When to Use

- Multi-step reasoning
- Decision-making workflows
- Iterative refinement
- Complex RAG systems
- Agentic applications

---

## ❓ Quiz Questions

### Question 1
What's the main difference between LangChain and LangGraph?
<details>
<summary>Answer</summary>
LangChain uses sequential chains for linear workflows, while LangGraph uses directed graphs that support branching, cycles, and conditional execution. LangGraph also has explicit state management.
</details>

### Question 2
What are the three types of edges in LangGraph?
<details>
<summary>Answer</summary>
1. Normal edges (always follow the path)
2. Conditional edges (decision points based on state)
3. Entry points (where execution begins)
</details>

### Question 3
Why is explicit state important in LangGraph?
<details>
<summary>Answer</summary>
Explicit state makes the system:
- Predictable and testable
- Easy to debug
- Possible to checkpoint and resume
- Clear about what data is shared between nodes
- Able to track execution history
</details>

### Question 4
Can LangGraph graphs have cycles? Why is this useful?
<details>
<summary>Answer</summary>
Yes! Cycles enable:
- Iterative refinement (try, evaluate, retry)
- Self-correction loops
- ReAct patterns (thought-action-observation cycles)
- Continuous improvement until a condition is met
</details>

### Question 5
What does "compiling" a graph do?
<details>
<summary>Answer</summary>
Compilation converts a StateGraph definition into a runnable application with methods like invoke(), stream(), and proper state management. It validates the graph structure and creates the execution runtime.
</details>

---

## 🎯 Mini-Project: First LangGraph

**Task**: Create a simple LangGraph that:
1. Takes a user message
2. Counts words in the message
3. If word count > 10: Summarize
4. If word count ≤ 10: Echo back
5. Return result

Use the examples above as reference.

**Starter code**: See [exercises/first-langgraph.py](./exercises/first-langgraph.py)

---

## 🚀 Next Steps

You now understand what LangGraph is and why it's powerful!

**Next Module**: [05 - Core Components of LangGraph](../05-langgraph-core-components/README.md)

Deep dive into nodes, edges, state, and control flow with hands-on examples!

---

## 📚 Additional Resources

- [LangGraph Official Docs](https://langchain-ai.github.io/langgraph/)
- [LangGraph vs LangChain](./concepts/langgraph-vs-langchain.md)
- [State Management Deep Dive](./concepts/state-management.md)
- [Graph Execution Model](./concepts/execution-model.md)

---

**Ready to master LangGraph components?** Continue to Module 05! 🚀

*Module 04 - Updated October 2025*
