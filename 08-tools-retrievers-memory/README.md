# Module 08: Integrating Tools, Retrievers & Memory

## 🎯 Learning Objectives

- Integrate external tools (calculator, web search, APIs)
- Build multi-retriever systems
- Implement conversation memory
- Create tool-calling agents
- Manage long-term and short-term memory
- Handle tool errors gracefully

---

## 🛠️ Part 1: Tool Integration

### Defining Tools

```python
# tools.py
from langchain.tools import Tool
from langchain_community.utilities import GoogleSearchAPIWrapper, WikipediaAPIWrapper
import requests

# 1. Calculator Tool
def calculator(expression: str) -> str:
    """Evaluate mathematical expressions"""
    try:
        result = eval(expression)  # Use sympy in production!
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

calculator_tool = Tool(
    name="Calculator",
    func=calculator,
    description="Useful for mathematical calculations. Input should be a valid Python expression."
)

# 2. Web Search Tool
search = GoogleSearchAPIWrapper()
search_tool = Tool(
    name="WebSearch",
    func=search.run,
    description="Search the web for current information. Use when knowledge base doesn't have the answer."
)

# 3. Wikipedia Tool
wikipedia = WikipediaAPIWrapper()
wiki_tool = Tool(
    name="Wikipedia",
    func=wikipedia.run,
    description="Search Wikipedia for factual information about concepts, people, places, etc."
)

# 4. Weather API Tool
def get_weather(city: str) -> str:
    """Get current weather for a city"""
    # Replace with actual API
    api_key = "your_api_key"
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}"
    
    try:
        response = requests.get(url)
        data = response.json()
        temp = data["main"]["temp"] - 273.15  # Convert to Celsius
        description = data["weather"][0]["description"]
        return f"Weather in {city}: {temp:.1f}°C, {description}"
    except:
        return f"Could not fetch weather for {city}"

weather_tool = Tool(
    name="Weather",
    func=get_weather,
    description="Get current weather for a city. Input should be a city name."
)

# Tool registry
TOOLS = {
    "calculator": calculator_tool,
    "web_search": search_tool,
    "wikipedia": wiki_tool,
    "weather": weather_tool
}
```

### Tool-Calling Node

```python
# tool_nodes.py
from typing import Dict, List
from agentic_state import AgenticRAGState
from tools import TOOLS
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4")

def select_tools(state: AgenticRAGState) -> Dict:
    """
    Determine which tools to use for the query
    """
    query = state["query"]
    
    tool_selection_prompt = f"""Given this query, determine which tools (if any) would be helpful.

Available tools:
- calculator: For math calculations
- web_search: For current events/web information
- wikipedia: For factual knowledge
- weather: For weather information
- vector_db: For internal knowledge base (always available)

Query: "{query}"

Respond with JSON:
{{
    "tools_needed": ["tool1", "tool2"],
    "reasoning": "why these tools"
}}
"""
    
    response = llm.invoke(tool_selection_prompt)
    
    import json
    try:
        selection = json.loads(response.content)
        tools_needed = selection["tools_needed"]
    except:
        tools_needed = ["vector_db"]  # Default to retrieval
    
    return {
        "selected_tools": tools_needed,
        "reasoning_trace": state["reasoning_trace"] + [f"Tools selected: {tools_needed}"]
    }


def execute_tools(state: AgenticRAGState) -> Dict:
    """
    Execute selected tools and gather results
    """
    query = state["query"]
    selected_tools = state.get("selected_tools", [])
    
    tool_results = []
    
    for tool_name in selected_tools:
        if tool_name == "vector_db":
            continue  # Handled by retrieval node
        
        tool = TOOLS.get(tool_name)
        if tool:
            try:
                result = tool.run(query)
                tool_results.append({
                    "tool": tool_name,
                    "result": result
                })
            except Exception as e:
                tool_results.append({
                    "tool": tool_name,
                    "result": f"Error: {str(e)}"
                })
    
    return {
        "tool_results": tool_results,
        "reasoning_trace": state["reasoning_trace"] + [f"Executed {len(tool_results)} tools"]
    }
```

---

## 🔍 Part 2: Multi-Retriever System

```python
# multi_retriever.py
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

class MultiRetrieverSystem:
    """
    Combines multiple retrieval strategies
    """
    
    def __init__(self, vectorstore, documents):
        # Dense retrieval (semantic)
        self.vector_retriever = vectorstore.as_retriever(
            search_kwargs={"k": 5}
        )
        
        # Sparse retrieval (keyword)
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        self.bm25_retriever.k = 5
        
        # Hybrid: Combine both
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[self.vector_retriever, self.bm25_retriever],
            weights=[0.7, 0.3]  # Favor semantic
        )
        
        # Compression: Re-rank and filter
        compressor = LLMChainExtractor.from_llm(llm)
        self.compressed_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=self.hybrid_retriever
        )
    
    def retrieve(self, query: str, strategy: str = "hybrid") -> List[Dict]:
        """
        Retrieve using specified strategy
        """
        if strategy == "semantic":
            retriever = self.vector_retriever
        elif strategy == "keyword":
            retriever = self.bm25_retriever
        elif strategy == "compressed":
            retriever = self.compressed_retriever
        else:  # hybrid
            retriever = self.hybrid_retriever
        
        docs = retriever.get_relevant_documents(query)
        
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "source": doc.metadata.get("source", "unknown")
            }
            for doc in docs
        ]


# Integration in node
def multi_retrieve(state: AgenticRAGState) -> Dict:
    """
    Use multi-retriever system
    """
    query = state["query"]
    retrieval_strategy = state.get("retrieval_strategy", "hybrid")
    
    multi_retriever = MultiRetrieverSystem(vectorstore, documents)
    docs = multi_retriever.retrieve(query, strategy=retrieval_strategy)
    
    return {"documents": docs}
```

---

## 🧠 Part 3: Memory Management

### Conversation Memory

```python
# memory.py
from typing import List, Dict
from datetime import datetime
import json

class ConversationMemory:
    """
    Manages conversation history and context
    """
    
    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self.conversations = []
        self.user_profile = {}
    
    def add_interaction(self, query: str, response: str, metadata: Dict = None):
        """
        Store a user-assistant interaction
        """
        interaction = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "response": response,
            "metadata": metadata or {}
        }
        
        self.conversations.append(interaction)
        
        # Keep only recent history
        if len(self.conversations) > self.max_history:
            self.conversations = self.conversations[-self.max_history:]
    
    def get_recent_context(self, n: int = 3) -> str:
        """
        Get recent conversation context
        """
        recent = self.conversations[-n:]
        context_parts = []
        
        for conv in recent:
            context_parts.append(f"User: {conv['query']}")
            context_parts.append(f"Assistant: {conv['response'][:100]}...")
        
        return "\n".join(context_parts)
    
    def extract_user_preferences(self, query: str, response: str):
        """
        Learn user preferences from interactions
        """
        # Simple keyword extraction (use NLP in production)
        keywords = ["prefer", "like", "interested in", "favorite"]
        
        for keyword in keywords:
            if keyword in query.lower():
                # Extract and store preference
                self.user_profile["interests"] = self.user_profile.get("interests", [])
                # Add extraction logic here
                pass
    
    def get_user_profile(self) -> Dict:
        """
        Get learned user profile
        """
        return self.user_profile
    
    def save(self, filepath: str):
        """
        Persist memory to disk
        """
        data = {
            "conversations": self.conversations,
            "user_profile": self.user_profile
        }
        with open(filepath, 'w') as f:
            json.dump(data, f)
    
    def load(self, filepath: str):
        """
        Load memory from disk
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.conversations = data.get("conversations", [])
            self.user_profile = data.get("user_profile", {})


# Global memory instance
memory = ConversationMemory()
```

### Memory-Aware Generation

```python
def generate_with_memory(state: AgenticRAGState) -> Dict:
    """
    Generate answer considering conversation history
    """
    query = state["query"]
    documents = state["documents"]
    
    # Get recent conversation context
    conversation_context = memory.get_recent_context(n=3)
    user_profile = memory.get_user_profile()
    
    # Build enhanced prompt
    context = "\n\n".join([doc["content"] for doc in documents])
    
    prompt = f"""You are a helpful assistant with memory of previous conversations.

Recent Conversation:
{conversation_context}

User Profile:
{json.dumps(user_profile, indent=2)}

Current Context:
{context}

Current Question: {query}

Instructions:
- Use conversation history for context and pronouns (e.g., "it", "that")
- Adapt tone based on user profile
- Reference previous interactions when relevant

Answer:"""
    
    response = llm.invoke(prompt)
    
    # Store interaction
    memory.add_interaction(query, response.content)
    
    return {"draft_answer": response.content}
```

---

## 🔗 Part 4: Complete Integrated System

```python
# integrated_agent.py
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Annotated
from langgraph.graph import add_messages

class IntegratedState(TypedDict):
    """State with tools and memory"""
    query: str
    query_type: str
    
    # Tools
    selected_tools: List[str]
    tool_results: List[Dict]
    
    # Retrieval
    documents: List[Dict]
    retrieval_strategy: str
    
    # Memory
    conversation_context: str
    user_profile: Dict
    
    # Output
    answer: str
    
    # Metadata
    messages: Annotated[List, add_messages]
    reasoning_trace: List[str]


def create_integrated_agent():
    """
    Create agent with tools, multi-retrieval, and memory
    """
    workflow = StateGraph(IntegratedState)
    
    # Nodes
    workflow.add_node("analyze", analyze_query)
    workflow.add_node("select_tools", select_tools)
    workflow.add_node("execute_tools", execute_tools)
    workflow.add_node("retrieve", multi_retrieve)
    workflow.add_node("generate", generate_with_memory)
    workflow.add_node("finalize", finalize_response)
    
    # Flow
    workflow.set_entry_point("analyze")
    workflow.add_edge("analyze", "select_tools")
    
    # Conditional: Use tools or go straight to retrieval?
    def needs_tools(state):
        return "execute" if state.get("selected_tools") else "retrieve"
    
    workflow.add_conditional_edges(
        "select_tools",
        needs_tools,
        {
            "execute": "execute_tools",
            "retrieve": "retrieve"
        }
    )
    
    workflow.add_edge("execute_tools", "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "finalize")
    workflow.add_edge("finalize", END)
    
    return workflow.compile()


integrated_agent = create_integrated_agent()
```

---

## 🎯 Example: Complete Interaction

```python
# example_usage.py

# Query 1: Uses retrieval + memory
result1 = integrated_agent.invoke({
    "query": "What is LangGraph?",
    # ... other fields
})

# Query 2: Uses tools (calculator)
result2 = integrated_agent.invoke({
    "query": "What's 15% of 349.99?",
})

# Query 3: Uses memory from Query 1
result3 = integrated_agent.invoke({
    "query": "How does it compare to LangChain?",  # "it" = LangGraph
})

# Query 4: Uses web search tool
result4 = integrated_agent.invoke({
    "query": "What happened in the news today about AI?",
})

# Query 5: Uses weather tool
result5 = integrated_agent.invoke({
    "query": "What's the weather in Tokyo?",
})
```

---

## 📝 Best Practices

### Tool Design
✅ Clear descriptions  
✅ Error handling  
✅ Input validation  
✅ Timeout limits  

### Memory Management
✅ Limit history size  
✅ Persist important data  
✅ Handle privacy concerns  
✅ Clear old data  

### Retrieval Strategy
✅ Combine semantic + keyword  
✅ Re-rank results  
✅ Filter by metadata  
✅ Cache frequent queries  

---

## 🚀 Next Module

**Next**: [09 - Deployment & Evaluation](../09-deployment-evaluation/README.md)

Learn to deploy, monitor, and evaluate your agentic RAG system!

---

*Module 08 - Updated October 2025*
