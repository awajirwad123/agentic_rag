# Module 03: What Makes RAG Agentic?

## 🎯 Learning Objectives

By the end of this module, you will:
- Understand the concept of "agency" in AI systems
- Identify the key characteristics that make RAG agentic
- Differentiate between reactive and agentic behaviors
- Recognize agentic design patterns
- Appreciate how agentic RAG solves traditional limitations

---

## 🤖 What is "Agency" in AI?

### The Fundamental Definition

**Agency** = The ability to:
1. **Perceive** the environment and situation
2. **Reason** about goals and strategies
3. **Plan** sequences of actions
4. **Act** using available tools
5. **Learn** from outcomes and adapt

### The Simple Analogy

```
🤖 Traditional RAG = Vending Machine
   Input → Fixed Process → Output
   No thinking, no adaptation

🧠 Agentic RAG = Personal Assistant  
   Request → Analyze → Plan → Execute → Verify → Deliver
   Thinks, adapts, verifies
```

### From Reactive to Agentic

```
REACTIVE SYSTEM:
┌────────┐    ┌─────────┐    ┌────────┐
│  Input │ -> │ Process │ -> │ Output │
└────────┘    └─────────┘    └────────┘

AGENTIC SYSTEM:
┌────────┐    ┌──────────────────────────────────┐    ┌────────┐
│  Input │ -> │  Perceive                        │ -> │ Output │
└────────┘    │     ↓                            │    └────────┘
              │  Reason/Plan                     │
              │     ↓                            │
              │  Act (Execute Tools)             │
              │     ↓                            │
              │  Observe Results                 │
              │     ↓                            │
              │  Adapt/Iterate ←─────────────────┤
              └──────────────────────────────────┘
```

---

## 🧩 The 7 Pillars of Agentic RAG

### 1. **Reasoning & Planning**

**What It Means**: Breaking down complex queries into manageable sub-tasks.

#### Example: Travel Planning
```
❓ Query: "Plan a 3-day trip to Tokyo for a vegetarian on a budget"

Traditional RAG:
└─ Retrieves: General Tokyo travel guide
   └─ Output: Generic recommendations

Agentic RAG:
└─ Reasons: This requires multiple types of information
   ├─ Sub-task 1: Find vegetarian restaurants in Tokyo
   ├─ Sub-task 2: Find budget accommodation
   ├─ Sub-task 3: Find free/cheap attractions
   ├─ Sub-task 4: Calculate costs and create itinerary
   └─ Synthesize: Combine into coherent 3-day plan
```

#### The Reasoning Process
```python
# Agentic RAG internal thought process
def handle_complex_query(query):
    # 1. Analyze query
    analysis = analyze_query_complexity(query)
    
    # 2. Decompose into sub-questions
    if analysis.is_complex:
        sub_questions = decompose(query)
        # ["What vegetarian restaurants are in Tokyo?",
        #  "What are budget hotels in Tokyo?",
        #  "What are free activities in Tokyo?"]
    
    # 3. Create execution plan
    plan = create_plan(sub_questions)
    
    # 4. Execute plan
    results = execute_plan(plan)
    
    # 5. Synthesize answer
    return synthesize(results, original_query=query)
```

---

### 2. **Self-Reflection & Verification**

**What It Means**: The system evaluates its own outputs and corrects mistakes.

#### Example: Fact Checking
```
Initial Retrieval → Generate Answer → Self-Check → Iterate if Needed

Step 1: Generate
"The Eiffel Tower is 450 meters tall"

Step 2: Self-Reflection
"Wait, let me verify this claim against the retrieved context..."

Step 3: Check Retrieved Context
Context: "The Eiffel Tower stands 330 meters tall"

Step 4: Correction
"I need to regenerate. The correct height is 330 meters."
```

#### Implementation Pattern
```python
def generate_with_verification(query, context):
    # Generate initial answer
    answer = llm.generate(query, context)
    
    # Self-reflect: Does answer align with context?
    verification = llm.verify(
        answer=answer,
        context=context,
        question=query
    )
    
    if verification.is_accurate:
        return answer
    else:
        # Regenerate with emphasis on accuracy
        return llm.generate(
            query, 
            context,
            instruction="Answer ONLY based on the context. "
                       "If unsure, say 'I don't know'."
        )
```

---

### 3. **Adaptive Retrieval Strategies**

**What It Means**: Different questions need different retrieval approaches.

#### Strategy Selection Matrix

```
Query Type           →  Retrieval Strategy
─────────────────────────────────────────────
"What is X?"         →  Dense vector search
"Latest news on X"   →  Time-filtered search
"Compare X vs Y"     →  Multi-query retrieval
"Step-by-step X"     →  Sequential document retrieval
"Summarize all X"    →  Exhaustive retrieval + aggregation
"Find errors in X"   →  Validation-focused retrieval
```

#### Example: Adaptive Strategy in Action
```python
# Query: "Compare iPhone 15 vs Samsung S24 battery life"

# Agentic RAG analyzes query type
query_type = classify_query(query)  # → "comparative"

if query_type == "comparative":
    # Extract entities to compare
    entities = extract_entities(query)  # → ["iPhone 15", "Samsung S24"]
    aspect = extract_aspect(query)      # → "battery life"
    
    # Retrieve separately for each entity
    results = {}
    for entity in entities:
        results[entity] = retrieve(
            query=f"{entity} {aspect} specifications",
            filters={"product": entity}
        )
    
    # Generate structured comparison
    return generate_comparison(results, aspect)

else:
    # Use standard retrieval
    return standard_retrieve(query)
```

---

### 4. **Tool Use & External Actions**

**What It Means**: The system can use tools beyond just retrieval.

#### Available Tools Example
```
┌─────────────────────────────────────────┐
│         AGENTIC RAG TOOLBOX             │
├─────────────────────────────────────────┤
│ 🔍 Retrieval Tools                      │
│   ├─ Vector search                      │
│   ├─ Keyword search                     │
│   ├─ SQL query                          │
│   └─ Web search                         │
│                                         │
│ 🧮 Computation Tools                    │
│   ├─ Calculator                         │
│   ├─ Code executor (Python)             │
│   └─ Data analyzer                      │
│                                         │
│ 🌐 External APIs                        │
│   ├─ Weather API                        │
│   ├─ Stock market API                   │
│   └─ Translation API                    │
│                                         │
│ ✅ Verification Tools                   │
│   ├─ Fact checker                       │
│   ├─ Citation validator                 │
│   └─ Source credibility scorer          │
└─────────────────────────────────────────┘
```

#### Example: Multi-Tool Execution
```python
# Query: "What's the price difference between Product A and B in EUR?"

# Agentic RAG's execution plan:
plan = [
    {
        "tool": "vector_search",
        "query": "Product A price",
        "extract": "price_usd"
    },
    {
        "tool": "vector_search", 
        "query": "Product B price",
        "extract": "price_usd"
    },
    {
        "tool": "currency_api",
        "action": "get_exchange_rate",
        "params": {"from": "USD", "to": "EUR"}
    },
    {
        "tool": "calculator",
        "action": "compute_difference",
        "params": {
            "price_a_eur": "price_a_usd * exchange_rate",
            "price_b_eur": "price_b_usd * exchange_rate"
        }
    }
]

# Execute plan
result = execute_tool_plan(plan)
```

---

### 5. **Memory & Context Management**

**What It Means**: Maintaining conversation state and learning from interactions.

#### Types of Memory

```
┌─────────────────────────────────────────────────┐
│              MEMORY HIERARCHY                   │
├─────────────────────────────────────────────────┤
│                                                 │
│  1. WORKING MEMORY (Current Conversation)       │
│     ┌────────────────────────────────────┐     │
│     │ User: "What's the capital of Japan?"│    │
│     │ Agent: "Tokyo"                     │     │
│     │ User: "What's its population?"     │     │
│     │ Agent: *knows "its" = Tokyo*       │     │
│     └────────────────────────────────────┘     │
│                                                 │
│  2. SHORT-TERM MEMORY (Current Session)         │
│     ┌────────────────────────────────────┐     │
│     │ Preferences learned this session:   │     │
│     │ - User prefers detailed answers     │     │
│     │ - User is interested in Asia        │     │
│     └────────────────────────────────────┘     │
│                                                 │
│  3. LONG-TERM MEMORY (Across Sessions)          │
│     ┌────────────────────────────────────┐     │
│     │ User profile:                       │     │
│     │ - Domain: Travel                    │     │
│     │ - Expertise: Beginner               │     │
│     │ - Frequent topics: Geography        │     │
│     └────────────────────────────────────┘     │
└─────────────────────────────────────────────────┘
```

#### Example: Context-Aware Conversation
```python
# Turn 1
User: "Tell me about the iPhone 15"
Agent: [Retrieves and explains iPhone 15]
Memory: {"discussed_products": ["iPhone 15"]}

# Turn 2
User: "How does its camera compare to the previous model?"
# Agentic RAG uses memory
Agent: *Realizes "its" = iPhone 15, "previous model" = iPhone 14*
       [Retrieves iPhone 14 camera specs]
       [Compares with iPhone 15]

# Turn 3
User: "What about battery life?"
# Still tracking context
Agent: *Knows we're still discussing iPhone 15 vs iPhone 14*
       [Retrieves battery comparison]
```

---

### 6. **Uncertainty Awareness**

**What It Means**: Knowing when you don't know and communicating confidence levels.

#### Confidence Scoring
```python
def generate_with_confidence(query, retrieved_docs):
    # Generate answer
    answer = llm.generate(query, retrieved_docs)
    
    # Assess confidence
    confidence = assess_confidence(
        answer=answer,
        retrieved_docs=retrieved_docs,
        query=query
    )
    
    if confidence.score > 0.8:
        return f"{answer}"
    
    elif confidence.score > 0.5:
        return f"{answer}\n\n(Note: Medium confidence. " \
               f"Based on limited information.)"
    
    else:
        return f"I found some information but I'm not confident: {answer}\n\n" \
               f"Reasons for low confidence:\n" \
               f"{confidence.reasons}\n\n" \
               f"Would you like me to search for more information?"
```

#### Example: Handling Gaps
```
Query: "What are the side effects of Drug XYZ?"

Retrieved: General drug information, but no side effects section

Traditional RAG:
"Common side effects include nausea and headaches"  ← HALLUCINATED

Agentic RAG:
"I found information about Drug XYZ, but the documents don't 
specifically mention side effects. I'd recommend:
1. Checking the official prescribing information
2. Consulting with a healthcare provider
Would you like me to search for the official drug documentation?"
```

---

### 7. **Iterative Refinement**

**What It Means**: If the first attempt fails, try different approaches.

#### The Refinement Loop

```
┌─────────────────────────────────────────┐
│     ITERATIVE REFINEMENT CYCLE          │
└─────────────────────────────────────────┘

Attempt 1: Standard retrieval
    ↓
Evaluate: Was it sufficient?
    ↓
   NO → Refine strategy
         ├─ Try different query formulation
         ├─ Expand search scope
         ├─ Use different retrieval method
         ├─ Break into sub-queries
         └─ Try again
    ↓
Attempt 2: Refined approach
    ↓
Evaluate: Better?
    ↓
  YES → Return answer
   NO → Refine further (up to max attempts)
```

#### Example: Progressive Refinement
```python
# Query: "Why is my app crashing?"

# Attempt 1: Broad search
results_1 = retrieve("app crashing causes")
if not_sufficient(results_1):
    
    # Attempt 2: Ask for clarification
    clarification = ask_user("What type of app? When does it crash?")
    # User: "Mobile app, crashes on startup"
    
    # Attempt 3: Refined search
    results_2 = retrieve("mobile app startup crash troubleshooting")
    if not_sufficient(results_2):
        
        # Attempt 4: Different strategy - error code search
        error_code = extract_error_from_logs()
        results_3 = retrieve(f"error code {error_code}")
        
        # Continue until sufficient or max attempts
```

---

## 🎨 Agentic RAG Architecture

### High-Level Design

```
┌───────────────────────────────────────────────────────────────┐
│                    AGENTIC RAG SYSTEM                         │
└───────────────────────────────────────────────────────────────┘

                        USER QUERY
                            ↓
                    ┌───────────────┐
                    │  QUERY        │
                    │  ANALYZER     │←─── Understanding &
                    └───────┬───────┘     Classification
                            ↓
                    ┌───────────────┐
                    │  PLANNER      │←─── Task Decomposition
                    │  (Reasoning)  │     Strategy Selection
                    └───────┬───────┘
                            ↓
              ┌─────────────┴──────────────┐
              ↓                            ↓
      ┌───────────────┐           ┌───────────────┐
      │  RETRIEVAL    │           │  TOOL         │
      │  AGENT        │           │  EXECUTOR     │
      └───────┬───────┘           └───────┬───────┘
              │                           │
              ├─ Vector Search            ├─ Calculator
              ├─ Keyword Search           ├─ Web Search
              ├─ SQL Query               ├─ API Calls
              └─ Hybrid Search           └─ Code Executor
              │                           │
              └─────────────┬─────────────┘
                            ↓
                    ┌───────────────┐
                    │  SYNTHESIZER  │←─── Combine Results
                    └───────┬───────┘     Generate Draft
                            ↓
                    ┌───────────────┐
                    │  VALIDATOR    │←─── Self-Check
                    │  (Reflection) │     Fact Verification
                    └───────┬───────┘
                            ↓
                    Decision: Acceptable?
                            ↓
                    ┌───────┴───────┐
                  YES              NO
                    ↓                ↓
            ┌───────────────┐   ┌───────────────┐
            │  RESPONSE     │   │  REFINE &     │
            │  FORMATTER    │   │  RETRY        │
            └───────┬───────┘   └───────┬───────┘
                    ↓                   ↓
               USER ANSWER         (Loop back to Planner)
```

---

## 🔄 Agentic Patterns in Action

### Pattern 1: ReAct (Reason + Act)

```
Query: "What's the weather in the capital of France?"

THOUGHT: I need to find the capital of France first, 
         then get weather for that city.

ACTION: Search knowledge base for "capital of France"
OBSERVATION: "The capital of France is Paris"

THOUGHT: Now I know the capital is Paris. I need weather data.

ACTION: Call weather API for Paris
OBSERVATION: "Paris: 18°C, Partly Cloudy"

THOUGHT: I have all the information needed.

ANSWER: "The weather in Paris (the capital of France) is 
         18°C and partly cloudy."
```

### Pattern 2: Plan-and-Execute

```
Query: "Create a comparison table of features for products A, B, and C"

PLAN:
1. Retrieve product A specifications
2. Retrieve product B specifications  
3. Retrieve product C specifications
4. Identify common features
5. Extract values for each feature
6. Format as table

EXECUTE:
Step 1: [Retrieve A] → Found specs for product A
Step 2: [Retrieve B] → Found specs for product B
Step 3: [Retrieve C] → Found specs for product C
Step 4: [Analyze] → Common features: Price, Size, Weight, Battery
Step 5: [Extract] → Values extracted
Step 6: [Format] → Table generated

RESULT: Comparison table delivered
```

### Pattern 3: Reflexion (Self-Critique)

```
Query: "Summarize the main findings from the research papers"

GENERATE (Attempt 1):
"The papers discuss various topics in machine learning..."

REFLECT:
"This summary is too vague. It doesn't capture specific findings.
Let me try again with more detail."

GENERATE (Attempt 2):
"The papers present three main findings:
1. Model architecture X improves accuracy by 15%
2. Training technique Y reduces compute by 30%
3. Dataset Z addresses bias issues
Each finding is supported by experimental results..."

REFLECT:
"This is better - specific, structured, and evidence-based."

RETURN: Attempt 2
```

---

## 💡 Solving Traditional RAG Problems with Agency

Let's revisit the problems from Module 02 and see how agentic RAG solves them:

| Problem | Traditional RAG | Agentic RAG Solution |
|---------|----------------|----------------------|
| **Poor Query** | Single retrieval attempt | Reformulate, ask clarifications, try multiple phrasings |
| **Context Limits** | Fixed top-k | Adaptive retrieval, iterative gathering, summarization |
| **Multi-Hop** | Single pass | Task decomposition, sequential retrieval, synthesis |
| **No Self-Correction** | One-shot generation | Validation loop, regeneration if needed |
| **Source Verification** | Similarity only | Credibility scoring, date filtering, cross-referencing |
| **Mismatch** | Fixed strategy | Adaptive strategy selection based on query type |
| **Hallucination** | No safeguards | Confidence scoring, fact-checking, uncertainty expression |
| **Static Strategy** | One approach | Dynamic strategy selection per query |
| **No Uncertainty** | Always answers | Expresses confidence, asks for clarification |
| **Scalability** | Linear degradation | Intelligent filtering, early stopping, optimization |

---

## 🎯 Practical Exercise: Designing Agentic Behavior

### Exercise 1: Add Agency to a Scenario

**Scenario**: Medical Q&A System

**Traditional RAG Flow**:
```
User: "Can I take ibuprofen?"
→ Retrieve docs about ibuprofen
→ Generate: "Ibuprofen is a common pain reliever..."
```

**Your Task**: Design an agentic version that:
1. Identifies what's missing (patient context)
2. Asks clarifying questions
3. Retrieves relevant contraindications
4. Provides cautious, context-aware response

<details>
<summary>Sample Solution</summary>

```python
# Agentic Medical Q&A

# Step 1: Analyze query
query_analysis = {
    "intent": "medication_safety",
    "medication": "ibuprofen",
    "missing_context": ["medical_history", "current_medications", "reason"]
}

# Step 2: Gather context through clarification
clarifications = ask_user([
    "Are you currently taking any other medications?",
    "Do you have any known allergies?",
    "What condition are you treating?",
    "Are you pregnant or breastfeeding?"
])

# Step 3: Multi-faceted retrieval
retrievals = {
    "contraindications": retrieve("ibuprofen contraindications"),
    "interactions": retrieve(f"ibuprofen interactions {current_meds}"),
    "dosage": retrieve("ibuprofen recommended dosage")
}

# Step 4: Reason about safety
safety_check = evaluate_safety(clarifications, retrievals)

# Step 5: Generate context-aware response
if safety_check.has_concerns:
    response = f"""
    Based on your information, there are some considerations:
    {safety_check.concerns}
    
    I strongly recommend consulting a healthcare provider before taking ibuprofen.
    
    If you need immediate pain relief, here are some general guidelines
    and alternatives: {safe_alternatives}
    """
else:
    response = f"""
    Generally, ibuprofen can be taken for {reason}, but here are
    important guidelines: {guidelines}
    
    However, this is general information. Always consult with a
    healthcare provider for personalized medical advice.
    """

return response
```
</details>

### Exercise 2: Compare Responses

For each query, write what Traditional RAG vs Agentic RAG would do:

**Query**: "What's the ROI of implementing this feature?"

<details>
<summary>Comparison</summary>

**Traditional RAG**:
```
→ Retrieves: Generic ROI calculation methods
→ Generates: "ROI is calculated as (Gain - Cost) / Cost × 100..."
→ Problem: Doesn't have specific cost/gain data for THIS feature
```

**Agentic RAG**:
```
→ Analyzes: This requires specific data about the feature
→ Plans:
  1. Identify which feature is being discussed
  2. Find implementation costs
  3. Find projected gains/benefits
  4. Find similar feature ROI case studies
  5. Calculate or estimate ROI
→ Executes:
  - Retrieves feature specifications
  - Retrieves cost estimates
  - Retrieves expected benefits
  - Uses calculator tool for computation
→ Validates: Checks if all data is present
→ Responds: Either calculated ROI with assumptions stated,
            or asks for missing data
```
</details>

---

## 🧠 Mental Models

### The Chess Player Analogy

```
TRADITIONAL RAG = Chess Beginner
- Sees current board state
- Makes one move based on immediate pattern
- Doesn't plan ahead
- Doesn't learn from mistakes

AGENTIC RAG = Chess Master  
- Sees current state
- Evaluates multiple possible moves
- Plans several moves ahead
- Adapts strategy based on opponent
- Learns from previous games
- Knows when position is uncertain
```

### The Doctor Analogy

```
TRADITIONAL RAG = Medical Questionnaire
- You input symptoms
- It returns matching conditions
- One-way interaction

AGENTIC RAG = Experienced Doctor
- Asks clarifying questions
- Orders tests (uses tools)
- Considers multiple diagnoses
- Weighs evidence
- Explains uncertainty
- Provides reasoned recommendation
```

---

## 📊 Characteristics Comparison

| Characteristic | Traditional RAG | Agentic RAG |
|---------------|----------------|-------------|
| **Decision Making** | Rule-based | Reasoning-based |
| **Adaptability** | Fixed pipeline | Dynamic strategy |
| **Error Handling** | Fails silently | Self-corrects |
| **Tool Use** | Retrieval only | Multiple tools |
| **Planning** | None | Multi-step plans |
| **Memory** | Stateless | Maintains context |
| **Transparency** | Black box | Explainable reasoning |
| **Learning** | Static | Can improve over time |
| **Interaction** | One-shot | Multi-turn conversation |

---

## 📝 Revision Summary

### What Makes RAG Agentic: The 7 Pillars

1. **Reasoning & Planning**: Breaking complex tasks into sub-tasks
2. **Self-Reflection**: Evaluating and correcting own outputs
3. **Adaptive Strategies**: Choosing the right approach for each query
4. **Tool Use**: Leveraging external capabilities
5. **Memory**: Maintaining context and learning
6. **Uncertainty Awareness**: Knowing and communicating confidence
7. **Iterative Refinement**: Trying different approaches until success

### Key Differences

**Traditional RAG**: Input → Fixed Process → Output  
**Agentic RAG**: Input → Reason → Plan → Act → Reflect → Refine → Output

### Core Behaviors

- **Proactive**: Anticipates needs, asks clarifying questions
- **Adaptive**: Changes strategy based on context
- **Verifiable**: Can explain reasoning and cite sources
- **Robust**: Handles failures gracefully
- **Transparent**: Shows confidence and uncertainty

---

## ❓ Quiz Questions

### Question 1
Name the 7 pillars of agentic RAG.
<details>
<summary>Answer</summary>
1. Reasoning & Planning
2. Self-Reflection & Verification
3. Adaptive Retrieval Strategies
4. Tool Use & External Actions
5. Memory & Context Management
6. Uncertainty Awareness
7. Iterative Refinement
</details>

### Question 2
How does agentic RAG handle multi-hop questions differently than traditional RAG?
<details>
<summary>Answer</summary>
Agentic RAG decomposes the question into sub-questions, executes sequential retrievals for each sub-question, synthesizes information across steps, and can iterate if initial attempts are insufficient. Traditional RAG only does a single retrieval pass.
</details>

### Question 3
What does "self-reflection" mean in agentic RAG?
<details>
<summary>Answer</summary>
The system evaluates its own generated output against the retrieved context and query to check for accuracy, completeness, and consistency. If issues are detected, it can regenerate or seek additional information.
</details>

### Question 4
Why is uncertainty awareness important in agentic systems?
<details>
<summary>Answer</summary>
It prevents hallucination and builds user trust. The system can communicate when it's not confident, when information is incomplete or contradictory, and when it needs more clarification—rather than generating plausible-sounding but potentially incorrect answers.
</details>

### Question 5
Give an example of tool use in agentic RAG beyond just retrieval.
<details>
<summary>Answer</summary>
Examples include:
- Calculator for mathematical computations
- Code executor for running Python scripts
- External APIs (weather, stock prices, translations)
- SQL queries for structured data
- Web search for real-time information
- Fact-checking tools for verification
</details>

---

## 🎯 Mini-Project: Design an Agentic Flow

**Task**: Design the agentic behavior for a customer support chatbot.

**Scenario**: User asks "My order hasn't arrived"

Create a flow diagram showing:
1. How the agent analyzes this query
2. What clarifying questions it might ask
3. What tools/retrievals it would use
4. How it would verify information
5. What the final response would include

**Template**:
```markdown
## Agentic Flow: Late Order Support

### 1. Query Analysis
- Intent: [Identified intent]
- Required Info: [What's needed to help]
- Missing Context: [What's not provided]

### 2. Clarification Strategy
- Questions to ask: [List]

### 3. Execution Plan
- Step 1: [Action]
- Step 2: [Action]
- ...

### 4. Tool Usage
- Tool: [Which tool]
- Purpose: [Why]

### 5. Verification
- Check: [What to verify]

### 6. Response Template
[Your response structure]
```

**See Example**: [exercises/agentic-flow-design.md](./exercises/agentic-flow-design.md)

---

## 🚀 Next Steps

You now understand what makes RAG agentic! Next, we'll learn about **LangGraph**, the framework that makes building agentic systems practical and scalable.

**Next Module**: [04 - LangGraph Overview](../04-langgraph-overview/README.md)

Discover how LangGraph enables you to build these agentic behaviors!

---

## 📚 Additional Resources

- [ReAct Pattern Paper](https://arxiv.org/abs/2210.03629)
- [Agent Design Patterns](./concepts/agent-patterns.md)
- [Agentic System Architecture](./concepts/agentic-architecture.md)
- [Tool Use Best Practices](./concepts/tool-use-guide.md)

---

**Ready for LangGraph?** Continue to Module 04! 🚀

*Module 03 - Updated October 2025*
