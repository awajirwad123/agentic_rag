# Module 01: Introduction to RAG (Retrieval-Augmented Generation)

## 🎯 Learning Objectives

By the end of this module, you will:
- Understand what RAG is and why it exists
- Explain the three core components of RAG
- Identify real-world use cases for RAG
- Recognize when to use RAG vs fine-tuning
- Build a mental model of the RAG pipeline

---

## 📖 What is RAG?

### The Simple Explanation

Imagine you're taking an **open-book exam** instead of a closed-book one. You can look up information in your textbooks before answering questions. RAG works the same way for AI models!

**RAG = Retrieval-Augmented Generation**

- **Retrieval**: Finding relevant information from external sources
- **Augmented**: Adding that information to the context
- **Generation**: Producing an answer based on both the question and retrieved info

### The Problem RAG Solves

Large Language Models (LLMs) like GPT-4, Claude, or Llama have impressive knowledge, but:

❌ **Knowledge Cutoff**: They only know information from their training data (e.g., up to April 2023)  
❌ **No Private Data**: They can't access your company's internal documents  
❌ **Hallucinations**: They might confidently generate incorrect information  
❌ **Expensive Updates**: Retraining or fine-tuning for new information is costly  

✅ **RAG solves this** by giving the model access to external, up-to-date information at query time!

---

## 🏗️ The RAG Architecture

### Core Components

```
┌─────────────────────────────────────────────────────────────────┐
│                         RAG PIPELINE                            │
└─────────────────────────────────────────────────────────────────┘

    USER QUERY                                    KNOWLEDGE BASE
        │                                              │
        │                                              │
        ▼                                              ▼
   ┌─────────┐                                  ┌──────────┐
   │ Encoder │                                  │ Documents│
   │  (LLM)  │                                  │  Chunks  │
   └────┬────┘                                  └─────┬────┘
        │                                              │
        │ Embedding                                    │ Embeddings
        ▼                                              ▼
   ┌─────────────┐                              ┌──────────────┐
   │Query Vector │                              │Vector Store  │
   └──────┬──────┘                              │  (Database)  │
          │                                     └──────┬───────┘
          │                                            │
          │         ┌──────────────────────────────────┘
          │         │  Top-K Similar Documents
          │         │
          ▼         ▼
      ┌────────────────┐
      │   RETRIEVER    │
      │  (Similarity   │
      │     Search)    │
      └────────┬───────┘
               │
               │ Retrieved Context
               ▼
         ┌──────────┐
         │ Prompt   │
         │Constructor│
         └─────┬────┘
               │
               │ Augmented Prompt
               ▼
         ┌──────────┐
         │   LLM    │
         │Generator │
         └─────┬────┘
               │
               ▼
          RESPONSE
```

### Step-by-Step Flow

**1. Indexing Phase (Done Once)**
```
Documents → Split into Chunks → Create Embeddings → Store in Vector DB
```

**2. Retrieval Phase (Per Query)**
```
User Query → Create Embedding → Search Vector DB → Get Top-K Relevant Chunks
```

**3. Generation Phase (Per Query)**
```
Retrieved Context + User Query → Augmented Prompt → LLM → Generated Answer
```

---

## 🌍 Real-World Examples

### Example 1: Customer Support Chatbot

**Scenario**: A company has 10,000 support articles and wants AI-powered help.

**Without RAG**:
- LLM doesn't know company-specific information
- Responses are generic and unhelpful
- Need to fine-tune on all articles (expensive!)

**With RAG**:
```python
# User asks: "How do I reset my password?"

# Step 1: Retrieve relevant articles
retrieved_docs = [
    "Password Reset Guide - Step 1: Click 'Forgot Password'...",
    "Account Security FAQ - Password requirements...",
    "Troubleshooting Login Issues - Common password problems..."
]

# Step 2: Augment prompt
prompt = f"""
Based on these support articles:
{retrieved_docs}

Answer the user's question: How do I reset my password?
"""

# Step 3: Generate answer
# LLM produces accurate, company-specific response
```

### Example 2: Legal Document Analysis

**Scenario**: Lawyer needs to find relevant case law from 100,000 legal documents.

```
Query: "What are the precedents for breach of contract in software licensing?"

Retrieval: Top 10 most relevant case documents
Generation: Summary of legal precedents with citations
```

### Example 3: Medical Research Assistant

**Scenario**: Doctor queries latest research papers about a rare disease.

```
Query: "Latest treatments for autoimmune encephalitis in children"

Retrieval: Recent papers from PubMed, clinical trials
Generation: Synthesized summary of current treatment approaches
```

---

## 🔬 How RAG Works: Deep Dive

### 1. Document Processing

```python
# Example document
document = """
The Eiffel Tower was completed in 1889 and stands 330 meters tall.
It was designed by Gustave Eiffel for the 1889 World's Fair in Paris.
"""

# Chunking strategy
chunks = [
    "The Eiffel Tower was completed in 1889 and stands 330 meters tall.",
    "It was designed by Gustave Eiffel for the 1889 World's Fair in Paris."
]
```

**Why chunk?**
- Models have token limits
- Smaller chunks = more precise retrieval
- Better matching with queries

### 2. Embedding Generation

**Embeddings** convert text into numerical vectors that capture semantic meaning.

```python
# Simplified illustration
text = "The Eiffel Tower is in Paris"
embedding = [0.234, -0.891, 0.445, ..., 0.123]  # 768-1536 dimensions

# Similar texts have similar vectors
text2 = "The Eiffel Tower is located in France"
embedding2 = [0.229, -0.887, 0.441, ..., 0.119]  # Close to embedding1!

# Different texts have different vectors
text3 = "How to bake chocolate cookies"
embedding3 = [-0.891, 0.234, -0.667, ..., 0.891]  # Far from embedding1
```

**Key Insight**: Semantic similarity = Vector proximity

### 3. Vector Similarity Search

```python
# Cosine similarity example
query_vector = [0.5, 0.5, 0.5]
doc_vector_1 = [0.6, 0.4, 0.5]  # Similarity: 0.95 (high!)
doc_vector_2 = [-0.6, -0.4, -0.5]  # Similarity: -0.95 (opposite!)

# Return top-k most similar documents
```

### 4. Prompt Augmentation

```python
# Original query
query = "What is the height of the Eiffel Tower?"

# Retrieved context
context = "The Eiffel Tower was completed in 1889 and stands 330 meters tall."

# Augmented prompt
augmented_prompt = f"""
Answer the question based on the context below.

Context: {context}

Question: {query}

Answer:
"""

# LLM generates: "The Eiffel Tower stands 330 meters tall."
```

---

## 🆚 RAG vs Fine-Tuning vs Prompt Engineering

| Aspect | RAG | Fine-Tuning | Prompt Engineering |
|--------|-----|-------------|-------------------|
| **Knowledge Updates** | ✅ Easy (add docs) | ❌ Need retraining | ❌ Manual updates |
| **Cost** | 💰 Low | 💰💰💰 High | 💰 Very low |
| **Accuracy on Facts** | ✅ High | ⚠️ Can hallucinate | ⚠️ Limited by context |
| **Setup Time** | ⏱️ Hours | ⏱️ Days/Weeks | ⏱️ Minutes |
| **Use Case** | Dynamic knowledge | Task specialization | General guidance |

**When to use RAG**:
- Knowledge changes frequently (news, docs, research)
- You have large knowledge bases
- Need factual accuracy with citations
- Want cost-effective solution

**When to use Fine-Tuning**:
- Need specific behavior or style
- Task-specific optimization
- Have labeled training data
- Knowledge is stable

**When to use Prompt Engineering**:
- Simple tasks
- No external knowledge needed
- Quick prototyping

---

## 💡 Real-World Use Cases

### 1. **Enterprise Knowledge Management**
- Internal wiki/documentation search
- Employee onboarding assistant
- Policy and compliance Q&A

### 2. **E-commerce**
- Product recommendations with reasoning
- Customer review analysis
- Inventory and spec lookup

### 3. **Healthcare**
- Medical literature search
- Patient record analysis
- Drug interaction checking

### 4. **Education**
- Personalized tutoring
- Research paper summarization
- Curriculum-specific Q&A

### 5. **Financial Services**
- Market research reports
- Regulatory compliance
- Investment analysis

---

## 🎯 Practical Exercise: Understanding RAG

### Exercise 1: Identify the Components

For each scenario, identify which RAG component is being described:

1. Converting "What is Python?" into a numerical vector
2. Storing 10,000 product descriptions in a searchable database
3. Finding the 5 most relevant documentation pages
4. Combining retrieved docs with a user query before sending to GPT-4

<details>
<summary>Click for answers</summary>

1. **Embedding** (converting text to vectors)
2. **Vector Store** (database for embeddings)
3. **Retrieval** (similarity search)
4. **Augmentation** (prompt construction)
</details>

### Exercise 2: Design a RAG System

**Scenario**: You're building a RAG system for a university library with 50,000 academic papers.

Design the system by answering:
1. What will you use as your knowledge base?
2. How will you chunk the documents?
3. What embeddings model might you use?
4. What vector database could you choose?
5. How would you handle updates (new papers)?

<details>
<summary>Sample solution</summary>

1. **Knowledge Base**: PDF papers converted to text
2. **Chunking**: 
   - By abstract, introduction, methodology, results, conclusion
   - ~500 token chunks with 50 token overlap
3. **Embeddings**: 
   - OpenAI text-embedding-ada-002 or
   - Sentence-transformers (open source)
4. **Vector DB**: 
   - Pinecone (managed), Weaviate, or ChromaDB (local)
5. **Updates**: 
   - Incremental indexing when new papers arrive
   - Background job to process and add to vector store
</details>

---

## 📊 Key Advantages of RAG

✅ **Up-to-date Information**: Add new documents anytime  
✅ **Source Attribution**: Can cite which document was used  
✅ **Cost Effective**: No expensive retraining  
✅ **Privacy**: Keep sensitive data in your own vector store  
✅ **Flexibility**: Swap out knowledge bases easily  
✅ **Transparency**: See what was retrieved  
✅ **Domain Adaptation**: Works across industries  

## ⚠️ Current Limitations (We'll solve these in later modules!)

❌ **Context Window**: Limited by LLM's token capacity  
❌ **Retrieval Quality**: Depends on embedding quality  
❌ **No Reasoning**: Simple retrieve-and-generate (not "agentic")  
❌ **Single-shot**: One retrieval attempt only  
❌ **No Verification**: Doesn't check if answer is correct  

> **Note**: These limitations are why we need **Agentic RAG** (Module 03)!

---

## 🧠 Mental Models to Remember

### The Library Analogy
```
Traditional LLM: Memorizing encyclopedia before the exam
RAG: Having access to a library during the exam
Agentic RAG: Having a research assistant who knows how to use the library
```

### The Recipe Analogy
```
Question: How do I make pasta carbonara?

Traditional: "I remember... eggs, pasta, bacon... probably?"
RAG: *Looks up recipe* "According to this cookbook, you need..."
Agentic RAG: *Checks multiple cookbooks, compares, verifies* "Based on 5 authentic Italian sources..."
```

---

## 📝 Revision Summary

### Key Concepts
- **RAG** augments LLM generation with retrieved external knowledge
- **Three phases**: Indexing → Retrieval → Generation
- **Core components**: Embeddings, Vector Store, Retriever, Generator
- **Benefits**: Up-to-date, cost-effective, transparent
- **Use cases**: Any scenario requiring access to external knowledge

### Important Terms
- **Embeddings**: Vector representations of text
- **Vector Store**: Database for similarity search
- **Chunking**: Splitting documents into smaller pieces
- **Retrieval**: Finding relevant information
- **Augmentation**: Adding context to prompts

---

## ❓ Quiz Questions

Test your understanding:

### Question 1
What are the three main components of RAG?
<details>
<summary>Answer</summary>
Retrieval, Augmentation, and Generation
</details>

### Question 2
Why do we create embeddings of documents?
<details>
<summary>Answer</summary>
To enable semantic similarity search - similar meanings have similar vector representations, allowing us to find relevant documents for a query.
</details>

### Question 3
When should you choose RAG over fine-tuning?
<details>
<summary>Answer</summary>
When:
- Knowledge changes frequently
- You need factual accuracy with sources
- Cost is a concern
- You have a large, dynamic knowledge base
</details>

### Question 4
What is the main limitation of basic RAG that makes it "non-agentic"?
<details>
<summary>Answer</summary>
Basic RAG does a single, simple retrieve-and-generate operation without reasoning, verification, or the ability to try different strategies if the first attempt fails.
</details>

### Question 5
In the RAG pipeline, what happens during the "augmentation" step?
<details>
<summary>Answer</summary>
The retrieved context is combined with the user's query to create an enriched prompt that is sent to the LLM for generation.
</details>

---

## 🎯 Mini-Project: Conceptual Design

**Task**: Design a RAG system for a recipe website with 10,000 recipes.

Create a document that includes:
1. System architecture diagram (can be text-based)
2. Document chunking strategy
3. Example queries and expected retrievals
4. Prompt template for augmentation

**Example Solution**: See [exercises/recipe-rag-design.md](./exercises/recipe-rag-design.md)

---

## 🚀 Next Steps

You now understand the fundamentals of RAG! 

**Next Module**: [02 - Limitations of Traditional RAG](../02-limitations-traditional-rag/README.md)

We'll explore where basic RAG falls short and why we need more sophisticated approaches.

---

## 📚 Additional Resources

- [RAG Paper (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [Vector Embeddings Explained](./concepts/embeddings-deep-dive.md)
- [Chunking Strategies Guide](./concepts/chunking-strategies.md)
- [Vector Database Comparison](./concepts/vector-db-comparison.md)

---

**Questions or feedback?** Move on to Module 02 when you're ready!

*Module 01 - Updated October 2025*
