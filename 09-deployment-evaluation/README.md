# Module 09: Deployment & Evaluation

## 🎯 Learning Objectives

- Deploy LangGraph applications to production
- Implement monitoring and logging
- Evaluate RAG system performance
- Optimize for cost and latency
- Handle errors and failures gracefully
- Scale your agentic RAG system

---

## 🚀 Part 1: Deployment Strategies

### Option 1: FastAPI Service

```python
# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agentic_graph import agentic_rag
import logging

app = FastAPI(title="Agentic RAG API")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QueryRequest(BaseModel):
    query: str
    conversation_id: str = None

class QueryResponse(BaseModel):
    answer: str
    confidence: float
    sources: list
    reasoning_trace: list

@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """
    Query the agentic RAG system
    """
    try:
        logger.info(f"Query received: {request.query}")
        
        result = agentic_rag.invoke({
            "query": request.query,
            # ... initialize state
        })
        
        return QueryResponse(
            answer=result["final_answer"],
            confidence=result["confidence_score"],
            sources=[doc["metadata"] for doc in result["documents"]],
            reasoning_trace=result["reasoning_trace"]
        )
    
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

# Run with: uvicorn app:app --reload
```

### Option 2: LangServe Deployment

```python
# serve.py
from langserve import add_routes
from fastapi import FastAPI
from agentic_graph import agentic_rag

app = FastAPI(title="LangGraph RAG Server")

# Add LangGraph routes
add_routes(
    app,
    agentic_rag,
    path="/rag",
)

# Run with: uvicorn serve:app --host 0.0.0.0 --port 8000
```

### Option 3: Docker Containerization

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 8000

# Run application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
# docker-compose.yml
version: '3.8'

services:
  rag-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    volumes:
      - ./data:/app/data
      - ./chroma_db:/app/chroma_db
```

---

## 📊 Part 2: Evaluation Framework

### Metrics

```python
# evaluation.py
from typing import List, Dict
import numpy as np
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_recall,
    context_precision
)

class RAGEvaluator:
    """
    Evaluate RAG system performance
    """
    
    def __init__(self):
        self.metrics = {
            "answer_relevancy": answer_relevancy,
            "faithfulness": faithfulness,
            "context_recall": context_recall,
            "context_precision": context_precision
        }
    
    def evaluate_batch(self, test_cases: List[Dict]) -> Dict:
        """
        Evaluate system on test cases
        
        test_case = {
            "query": str,
            "expected_answer": str,
            "actual_answer": str,
            "retrieved_contexts": List[str],
            "ground_truth_contexts": List[str]
        }
        """
        results = []
        
        for case in test_cases:
            scores = self.evaluate_single(case)
            results.append(scores)
        
        # Aggregate
        aggregated = {}
        for metric in self.metrics.keys():
            scores = [r[metric] for r in results]
            aggregated[metric] = {
                "mean": np.mean(scores),
                "std": np.std(scores),
                "min": np.min(scores),
                "max": np.max(scores)
            }
        
        return aggregated
    
    def evaluate_single(self, test_case: Dict) -> Dict:
        """
        Evaluate a single test case
        """
        scores = {}
        
        # Answer relevancy: How relevant is the answer to the query?
        scores["answer_relevancy"] = self.calculate_relevancy(
            test_case["query"],
            test_case["actual_answer"]
        )
        
        # Faithfulness: Is answer grounded in context?
        scores["faithfulness"] = self.calculate_faithfulness(
            test_case["actual_answer"],
            test_case["retrieved_contexts"]
        )
        
        # Context recall: Did we retrieve relevant context?
        scores["context_recall"] = self.calculate_recall(
            test_case["retrieved_contexts"],
            test_case["ground_truth_contexts"]
        )
        
        # Context precision: How precise is the retrieval?
        scores["context_precision"] = self.calculate_precision(
            test_case["retrieved_contexts"],
            test_case["ground_truth_contexts"]
        )
        
        return scores
    
    def calculate_relevancy(self, query: str, answer: str) -> float:
        """Simple cosine similarity (use proper metric in production)"""
        # Placeholder
        return 0.8
    
    def calculate_faithfulness(self, answer: str, contexts: List[str]) -> float:
        """Check if answer is supported by contexts"""
        # Placeholder
        return 0.9
    
    def calculate_recall(self, retrieved: List[str], ground_truth: List[str]) -> float:
        """Recall of relevant contexts"""
        if not ground_truth:
            return 0.0
        
        retrieved_set = set(retrieved)
        truth_set = set(ground_truth)
        
        overlap = len(retrieved_set.intersection(truth_set))
        return overlap / len(truth_set)
    
    def calculate_precision(self, retrieved: List[str], ground_truth: List[str]) -> float:
        """Precision of retrieved contexts"""
        if not retrieved:
            return 0.0
        
        retrieved_set = set(retrieved)
        truth_set = set(ground_truth)
        
        overlap = len(retrieved_set.intersection(truth_set))
        return overlap / len(retrieved_set)


# Usage
evaluator = RAGEvaluator()

test_cases = [
    {
        "query": "What is LangGraph?",
        "expected_answer": "A framework for building stateful multi-actor applications",
        "actual_answer": result["final_answer"],
        "retrieved_contexts": [doc["content"] for doc in result["documents"]],
        "ground_truth_contexts": ["LangGraph is a library..."]
    }
]

scores = evaluator.evaluate_batch(test_cases)
print(scores)
```

### Performance Monitoring

```python
# monitoring.py
import time
import logging
from functools import wraps
from prometheus_client import Counter, Histogram, Gauge

# Metrics
query_counter = Counter('rag_queries_total', 'Total queries processed')
query_duration = Histogram('rag_query_duration_seconds', 'Query processing time')
error_counter = Counter('rag_errors_total', 'Total errors')
confidence_gauge = Gauge('rag_confidence_score', 'Answer confidence score')

def monitor_query(func):
    """
    Decorator to monitor query performance
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        query_counter.inc()
        
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            
            duration = time.time() - start_time
            query_duration.observe(duration)
            
            if "confidence_score" in result:
                confidence_gauge.set(result["confidence_score"])
            
            logging.info(f"Query processed in {duration:.2f}s")
            return result
        
        except Exception as e:
            error_counter.inc()
            logging.error(f"Query failed: {str(e)}")
            raise
    
    return wrapper


@monitor_query
def query_rag_monitored(query: str):
    return agentic_rag.invoke({"query": query, ...})
```

---

## ⚡ Part 3: Optimization

### Caching

```python
# cache.py
from functools import lru_cache
import hashlib
import json

class QueryCache:
    """
    Cache query results
    """
    
    def __init__(self, max_size: int = 100):
        self.cache = {}
        self.max_size = max_size
        self.access_count = {}
    
    def _hash_query(self, query: str) -> str:
        return hashlib.md5(query.encode()).hexdigest()
    
    def get(self, query: str):
        key = self._hash_query(query)
        if key in self.cache:
            self.access_count[key] = self.access_count.get(key, 0) + 1
            return self.cache[key]
        return None
    
    def set(self, query: str, result: Dict):
        key = self._hash_query(query)
        
        # Evict least accessed if full
        if len(self.cache) >= self.max_size:
            lru_key = min(self.access_count, key=self.access_count.get)
            del self.cache[lru_key]
            del self.access_count[lru_key]
        
        self.cache[key] = result
        self.access_count[key] = 0


cache = QueryCache()

def query_with_cache(query: str):
    # Check cache
    cached = cache.get(query)
    if cached:
        return cached
    
    # Process query
    result = agentic_rag.invoke({"query": query, ...})
    
    # Cache result
    cache.set(query, result)
    
    return result
```

### Batch Processing

```python
# batch_processing.py
from typing import List
import asyncio

async def process_queries_batch(queries: List[str]) -> List[Dict]:
    """
    Process multiple queries efficiently
    """
    tasks = []
    for query in queries:
        task = asyncio.create_task(process_single_query(query))
        tasks.append(task)
    
    results = await asyncio.gather(*tasks)
    return results

async def process_single_query(query: str) -> Dict:
    # Async processing
    result = agentic_rag.invoke({"query": query, ...})
    return result
```

---

## 🔧 Part 4: Error Handling

```python
# error_handling.py
from typing import Optional
import logging

class RAGError(Exception):
    """Base exception for RAG system"""
    pass

class RetrievalError(RAGError):
    """Retrieval failed"""
    pass

class GenerationError(RAGError):
    """Generation failed"""
    pass

def safe_query(query: str, max_retries: int = 3) -> Optional[Dict]:
    """
    Query with error handling and retries
    """
    for attempt in range(max_retries):
        try:
            result = agentic_rag.invoke({"query": query, ...})
            return result
        
        except RetrievalError as e:
            logging.warning(f"Retrieval failed (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                # Return fallback response
                return {
                    "final_answer": "I'm having trouble accessing the knowledge base. Please try again later.",
                    "confidence_score": 0.0
                }
        
        except GenerationError as e:
            logging.error(f"Generation failed (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                return {
                    "final_answer": "I encountered an error generating the response. Please rephrase your question.",
                    "confidence_score": 0.0
                }
        
        except Exception as e:
            logging.error(f"Unexpected error (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                return {
                    "final_answer": "An unexpected error occurred. Please try again.",
                    "confidence_score": 0.0
                }
    
    return None
```

---

## 📝 Best Practices Summary

### Deployment ✅
- Use containerization (Docker)
- Implement health checks
- Set up load balancing
- Use environment variables for config

### Monitoring ✅
- Log all queries and errors
- Track performance metrics
- Monitor confidence scores
- Alert on anomalies

### Optimization ✅
- Cache frequent queries
- Batch when possible
- Optimize retrieval (top-k, filters)
- Use async processing

### Error Handling ✅
- Graceful degradation
- Retry logic
- Fallback responses
- Clear error messages

---

## 🚀 Next: Mini-Project

**Next**: [Mini-Project: Intelligent Support Agent](../mini-project-support-agent/README.md)

Build a complete, production-ready agentic RAG system!

---

*Module 09 - Updated October 2025*
