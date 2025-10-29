# 🎓 Mini-Project: Intelligent Support Agent using Agentic RAG

## 📋 Project Overview

Build a **production-ready customer support agent** that:
- Answers questions from company documentation
- Uses multiple tools (search, calculator, ticket system)
- Maintains conversation memory
- Self-validates and improves responses
- Escalates to humans when needed
- Provides transparent reasoning

---

## 🎯 Features

✅ **Multi-source knowledge**: Internal docs + web search  
✅ **Tool integration**: Calculator, ticket lookup, escalation  
✅ **Conversation memory**: Context-aware responses  
✅ **Self-correction**: Validates and refines answers  
✅ **Confidence scoring**: Knows when to escalate  
✅ **Audit trail**: Full reasoning trace  

---

## 🏗️ Architecture

```
User Query
    ↓
┌─────────────────────────────────────────────┐
│ INTENT CLASSIFICATION                       │
│ (Technical? Billing? General?)              │
└─────────────────┬───────────────────────────┘
                  ↓
┌─────────────────────────────────────────────┐
│ CONTEXT RETRIEVAL                           │
│ • Previous conversation                     │
│ • User profile                              │
│ • Related tickets                           │
└─────────────────┬───────────────────────────┘
                  ↓
┌─────────────────────────────────────────────┐
│ TOOL SELECTION                              │
│ • Knowledge base search?                    │
│ • Ticket lookup?                            │
│ • Calculator?                               │
│ • Web search?                               │
└─────────────────┬───────────────────────────┘
                  ↓
┌─────────────────────────────────────────────┐
│ EXECUTION & SYNTHESIS                       │
│ • Execute tools                             │
│ • Retrieve documents                        │
│ • Generate draft answer                     │
└─────────────────┬───────────────────────────┘
                  ↓
┌─────────────────────────────────────────────┐
│ VALIDATION                                  │
│ • Is answer complete?                       │
│ • Is it accurate?                           │
│ • Confidence score                          │
└─────────────────┬───────────────────────────┘
                  ↓
        ┌─────────┴─────────┐
        ↓                   ↓
    HIGH CONF           LOW CONF
        ↓                   ↓
┌─────────────┐     ┌─────────────┐
│ RESPOND     │     │ ESCALATE TO │
│ TO USER     │     │ HUMAN       │
└─────────────┘     └─────────────┘
```

---

## 📁 Project Structure

```
mini-project-support-agent/
├── README.md                 # This file
├── requirements.txt          # Dependencies
├── .env.example             # Environment variables template
├── data/
│   ├── knowledge_base/      # Company documentation
│   ├── user_profiles/       # User data
│   └── tickets/             # Support tickets
├── src/
│   ├── __init__.py
│   ├── state.py             # State schema
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── classify.py      # Intent classification
│   │   ├── retrieve.py      # Document retrieval
│   │   ├── tools.py         # Tool definitions
│   │   ├── generate.py      # Answer generation
│   │   └── validate.py      # Validation
│   ├── graph.py             # LangGraph workflow
│   ├── memory.py            # Conversation memory
│   └── utils.py             # Helper functions
├── app.py                   # FastAPI application
├── tests/
│   ├── test_nodes.py
│   ├── test_graph.py
│   └── test_integration.py
└── notebooks/
    └── exploration.ipynb    # Development notebook
```

---

## 💻 Complete Implementation

### 1. State Schema

```python
# src/state.py
from typing import TypedDict, List, Dict, Literal, Annotated
from langgraph.graph import add_messages

class SupportAgentState(TypedDict):
    """State for support agent"""
    
    # User input
    query: str
    user_id: str
    conversation_id: str
    
    # Classification
    intent: Literal["technical", "billing", "general", "escalation"]
    urgency: Literal["low", "medium", "high", "critical"]
    
    # Context
    conversation_history: str
    user_profile: Dict
    related_tickets: List[Dict]
    
    # Tools
    tools_needed: List[str]
    tool_results: List[Dict]
    
    # Retrieval
    documents: List[Dict]
    retrieval_strategy: str
    
    # Generation
    draft_answer: str
    final_answer: str
    
    # Validation
    is_complete: bool
    is_accurate: bool
    confidence: float
    should_escalate: bool
    
    # Output
    response_type: Literal["answer", "escalation", "clarification"]
    escalation_reason: str
    
    # Metadata
    messages: Annotated[List, add_messages]
    reasoning_trace: List[str]
    processing_time: float
```

### 2. Intent Classification

```python
# src/nodes/classify.py
from typing import Dict
from langchain_openai import ChatOpenAI
import json

llm = ChatOpenAI(model="gpt-4", temperature=0)

def classify_intent(state: Dict) -> Dict:
    """
    Classify user intent and urgency
    """
    query = state["query"]
    user_profile = state.get("user_profile", {})
    
    classification_prompt = f"""Classify this customer support query:

Query: "{query}"
User: {user_profile.get('tier', 'standard')} customer

Determine:
1. Intent: technical, billing, general, or escalation
2. Urgency: low, medium, high, or critical
3. Key entities mentioned (product names, error codes, etc.)

Respond in JSON:
{{
    "intent": "...",
    "urgency": "...",
    "entities": ["..."],
    "reasoning": "..."
}}
"""
    
    response = llm.invoke(classification_prompt)
    
    try:
        classification = json.loads(response.content)
    except:
        classification = {
            "intent": "general",
            "urgency": "medium",
            "entities": [],
            "reasoning": "Failed to parse"
        }
    
    reasoning_trace = [
        f"Intent: {classification['intent']} (Urgency: {classification['urgency']})",
        f"Reasoning: {classification['reasoning']}"
    ]
    
    return {
        "intent": classification["intent"],
        "urgency": classification["urgency"],
        "entities": classification.get("entities", []),
        "reasoning_trace": reasoning_trace
    }
```

### 3. Tool Definitions

```python
# src/nodes/tools.py
from langchain.tools import Tool
import random

def lookup_ticket(ticket_id: str) -> str:
    """Look up ticket details"""
    # Simulate ticket lookup
    return f"Ticket {ticket_id}: Status - Open, Priority - High, Created - 2 days ago"

def calculate_refund(amount: str) -> str:
    """Calculate refund amount"""
    try:
        amount_float = float(amount)
        refund = amount_float * 0.9  # 10% restocking fee
        return f"Refund amount: ${refund:.2f} (after 10% restocking fee)"
    except:
        return "Error: Invalid amount"

def check_order_status(order_id: str) -> str:
    """Check order status"""
    statuses = ["Processing", "Shipped", "Delivered", "Cancelled"]
    status = random.choice(statuses)
    return f"Order {order_id}: {status}"

def create_escalation_ticket(issue: str) -> str:
    """Create escalation ticket"""
    ticket_id = f"ESC-{random.randint(1000, 9999)}"
    return f"Escalation ticket created: {ticket_id}"

# Tool registry
SUPPORT_TOOLS = {
    "ticket_lookup": Tool(
        name="TicketLookup",
        func=lookup_ticket,
        description="Look up details of an existing support ticket. Input: ticket ID"
    ),
    "refund_calculator": Tool(
        name="RefundCalculator",
        func=calculate_refund,
        description="Calculate refund amount. Input: original amount"
    ),
    "order_status": Tool(
        name="OrderStatus",
        func=check_order_status,
        description="Check order status. Input: order ID"
    ),
    "escalate": Tool(
        name="Escalate",
        func=create_escalation_ticket,
        description="Escalate issue to human agent. Input: issue description"
    )
}
```

### 4. Complete Graph

```python
# src/graph.py
from langgraph.graph import StateGraph, END
from src.state import SupportAgentState
from src.nodes.classify import classify_intent
from src.nodes.retrieve import retrieve_documents
from src.nodes.tools import execute_tools
from src.nodes.generate import generate_answer
from src.nodes.validate import validate_response

def create_support_agent():
    """
    Create the support agent workflow
    """
    workflow = StateGraph(SupportAgentState)
    
    # Add nodes
    workflow.add_node("classify", classify_intent)
    workflow.add_node("load_context", load_context)
    workflow.add_node("select_tools", select_tools)
    workflow.add_node("execute_tools", execute_tools)
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("validate", validate_response)
    workflow.add_node("escalate", create_escalation)
    workflow.add_node("finalize", finalize_response)
    
    # Entry point
    workflow.set_entry_point("classify")
    
    # Fixed flow
    workflow.add_edge("classify", "load_context")
    workflow.add_edge("load_context", "select_tools")
    
    # Conditional: Need tools?
    def needs_tools(state):
        return "execute" if state.get("tools_needed") else "retrieve"
    
    workflow.add_conditional_edges(
        "select_tools",
        needs_tools,
        {"execute": "execute_tools", "retrieve": "retrieve"}
    )
    
    workflow.add_edge("execute_tools", "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "validate")
    
    # Conditional: Escalate or finalize?
    def should_escalate(state):
        if state.get("should_escalate"):
            return "escalate"
        elif not state.get("is_complete") and state.get("confidence", 0) < 0.5:
            return "escalate"
        else:
            return "finalize"
    
    workflow.add_conditional_edges(
        "validate",
        should_escalate,
        {
            "escalate": "escalate",
            "finalize": "finalize"
        }
    )
    
    workflow.add_edge("escalate", END)
    workflow.add_edge("finalize", END)
    
    return workflow.compile()


# Additional nodes
def load_context(state: Dict) -> Dict:
    """Load user context and conversation history"""
    from src.memory import memory
    
    conversation_history = memory.get_recent_context(
        conversation_id=state["conversation_id"],
        n=5
    )
    
    user_profile = memory.get_user_profile(state["user_id"])
    
    related_tickets = []  # Load from database
    
    return {
        "conversation_history": conversation_history,
        "user_profile": user_profile,
        "related_tickets": related_tickets
    }


def select_tools(state: Dict) -> Dict:
    """Determine which tools to use"""
    intent = state["intent"]
    query = state["query"]
    
    tools = []
    
    if "ticket" in query.lower() or "case" in query.lower():
        tools.append("ticket_lookup")
    
    if "refund" in query.lower() or "return" in query.lower():
        tools.append("refund_calculator")
    
    if "order" in query.lower() or "tracking" in query.lower():
        tools.append("order_status")
    
    if intent == "escalation" or state.get("urgency") == "critical":
        tools.append("escalate")
    
    return {"tools_needed": tools}


def create_escalation(state: Dict) -> Dict:
    """Create escalation to human agent"""
    from src.nodes.tools import SUPPORT_TOOLS
    
    reason = state.get("escalation_reason", "Low confidence in automated response")
    ticket_id = SUPPORT_TOOLS["escalate"].run(reason)
    
    response = f"""I've escalated your request to a human agent for personalized assistance.

Escalation Details:
- {ticket_id}
- Reason: {reason}
- Priority: {state.get('urgency', 'medium')}

A specialist will contact you within:
- Critical: 15 minutes
- High: 1 hour
- Medium: 4 hours
- Low: 24 hours

Is there anything else I can help you with in the meantime?
"""
    
    return {
        "response_type": "escalation",
        "final_answer": response,
        "escalation_reason": reason
    }


def finalize_response(state: Dict) -> Dict:
    """Finalize and format response"""
    answer = state["draft_answer"]
    confidence = state.get("confidence", 0.5)
    
    # Add confidence disclaimer if needed
    if confidence < 0.7:
        disclaimer = "\n\n*Please note: I'm moderately confident about this answer. If this doesn't resolve your issue, I can escalate to a human agent.*"
        answer += disclaimer
    
    # Add related resources
    if state.get("documents"):
        answer += "\n\nRelated resources:\n"
        for doc in state["documents"][:3]:
            source = doc.get("metadata", {}).get("source", "Knowledge Base")
            answer += f"- {source}\n"
    
    # Store interaction
    from src.memory import memory
    memory.add_interaction(
        conversation_id=state["conversation_id"],
        user_id=state["user_id"],
        query=state["query"],
        response=answer,
        confidence=confidence
    )
    
    return {
        "response_type": "answer",
        "final_answer": answer
    }


# Create agent
support_agent = create_support_agent()
```

### 5. FastAPI Application

```python
# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.graph import support_agent
import uuid
import logging

app = FastAPI(title="Intelligent Support Agent")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SupportQuery(BaseModel):
    query: str
    user_id: str
    conversation_id: str = None

class SupportResponse(BaseModel):
    answer: str
    response_type: str
    confidence: float
    reasoning_trace: list
    conversation_id: str

@app.post("/support", response_model=SupportResponse)
async def handle_support_query(request: SupportQuery):
    """
    Handle customer support query
    """
    try:
        # Generate conversation ID if not provided
        conversation_id = request.conversation_id or str(uuid.uuid4())
        
        # Initialize state
        initial_state = {
            "query": request.query,
            "user_id": request.user_id,
            "conversation_id": conversation_id,
            "intent": "general",
            "urgency": "medium",
            "conversation_history": "",
            "user_profile": {},
            "related_tickets": [],
            "tools_needed": [],
            "tool_results": [],
            "documents": [],
            "retrieval_strategy": "hybrid",
            "draft_answer": "",
            "final_answer": "",
            "is_complete": False,
            "is_accurate": False,
            "confidence": 0.0,
            "should_escalate": False,
            "response_type": "answer",
            "escalation_reason": "",
            "messages": [],
            "reasoning_trace": [],
            "processing_time": 0.0
        }
        
        # Process query
        result = support_agent.invoke(initial_state)
        
        return SupportResponse(
            answer=result["final_answer"],
            response_type=result["response_type"],
            confidence=result["confidence"],
            reasoning_trace=result["reasoning_trace"],
            conversation_id=conversation_id
        )
    
    except Exception as e:
        logger.error(f"Error processing support query: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.get("/")
async def root():
    return {
        "message": "Intelligent Support Agent API",
        "endpoints": {
            "POST /support": "Submit support query",
            "GET /health": "Health check"
        }
    }

# Run with: uvicorn app:app --reload
```

---

## 🧪 Testing

```python
# tests/test_integration.py
import pytest
from src.graph import support_agent

def test_technical_query():
    """Test technical support query"""
    result = support_agent.invoke({
        "query": "My API key isn't working",
        "user_id": "user123",
        # ... other fields
    })
    
    assert result["intent"] == "technical"
    assert result["final_answer"] != ""
    assert len(result["reasoning_trace"]) > 0

def test_billing_query():
    """Test billing query"""
    result = support_agent.invoke({
        "query": "I need a refund for order #12345",
        "user_id": "user123",
        # ...
    })
    
    assert "refund" in result["final_answer"].lower()
    assert "refund_calculator" in result.get("tools_needed", [])

def test_escalation():
    """Test escalation for complex issues"""
    result = support_agent.invoke({
        "query": "This is urgent! My production system is down!",
        "user_id": "user123",
        # ...
    })
    
    assert result["urgency"] in ["high", "critical"]
    # Should either answer with high confidence or escalate
    assert result["confidence"] > 0.8 or result["response_type"] == "escalation"
```

---

## 📝 Usage Examples

```python
# Example 1: Simple question
response = support_agent.invoke({
    "query": "How do I reset my password?",
    "user_id": "user123",
    # ...
})
# Result: Retrieves documentation, provides step-by-step guide

# Example 2: Requires calculation
response = support_agent.invoke({
    "query": "What's the refund for my $299.99 purchase?",
    "user_id": "user123",
    # ...
})
# Result: Uses calculator tool, provides refund amount

# Example 3: Complex issue → Escalation
response = support_agent.invoke({
    "query": "I've tried everything and my account is still locked. This is preventing me from working!",
    "user_id": "user123",
    # ...
})
# Result: Recognizes urgency, escalates to human
```

---

## 🎓 Learning Outcomes

By completing this project, you've learned to:

✅ Build end-to-end agentic RAG systems  
✅ Integrate multiple tools and data sources  
✅ Implement self-validation and confidence scoring  
✅ Handle escalation and human-in-the-loop  
✅ Deploy as a production API  
✅ Test and evaluate performance  

---

## 🚀 Next Steps

### Enhancements:
1. **Add more tools**: Email, SMS, CRM integration
2. **Improve memory**: User preference learning
3. **Multi-language**: Support international customers
4. **Analytics**: Track resolution rates, satisfaction
5. **A/B testing**: Test different strategies

### Deployment:
1. Deploy to cloud (AWS, Azure, GCP)
2. Add authentication and rate limiting
3. Set up monitoring and alerting
4. Create admin dashboard
5. Implement feedback collection

---

## 🎉 Congratulations!

You've completed the **Agentic RAG with LangGraph** tutorial and built a sophisticated, production-ready AI system!

**Share your project**:
- GitHub repository
- Blog post about your learnings
- Demo video
- Community showcase

---

*Mini-Project - Updated October 2025*
