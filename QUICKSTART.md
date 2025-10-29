# 🚀 Quick Start Guide

## Prerequisites

- **Python 3.9+** installed
- **OpenAI API key** (or another LLM provider)
- **Git** (optional, for version control)

---

## ⚡ 5-Minute Setup

### 1. Install Dependencies

```bash
# Navigate to project directory
cd LangGraph

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example environment file
copy .env.example .env

# Edit .env and add your API key:
# OPENAI_API_KEY=sk-your-actual-key-here
```

### 3. Run Your First Example

```bash
# Create a simple test file
```

Save this as `test_rag.py`:

```python
import os
from dotenv import load_dotenv

# Load environment
load_dotenv()

# Verify setup
if os.getenv("OPENAI_API_KEY"):
    print("✓ OpenAI API key loaded")
else:
    print("✗ OpenAI API key not found. Check your .env file")
    exit(1)

# Test imports
try:
    from langchain_openai import ChatOpenAI
    from langgraph.graph import StateGraph
    print("✓ All dependencies installed correctly")
except ImportError as e:
    print(f"✗ Import error: {e}")
    exit(1)

# Run a simple LLM test
try:
    llm = ChatOpenAI(model="gpt-3.5-turbo")
    response = llm.invoke("Say 'Setup successful!'")
    print(f"✓ LLM connection working: {response.content}")
except Exception as e:
    print(f"✗ LLM error: {e}")
    exit(1)

print("\n🎉 Your environment is ready! Start with Module 01.")
```

Run it:
```bash
python test_rag.py
```

---

## 📚 Learning Path

### Beginner Track (8-12 hours)
```
Day 1: Modules 01-02 (Fundamentals)
Day 2: Modules 03-04 (Agentic Concepts + LangGraph Intro)
Day 3: Module 05-06 (Components + First RAG System)
```

### Intermediate Track (12-16 hours)
```
Week 1:
  - Modules 01-06: Foundations and Basic RAG
  - Build and experiment with examples

Week 2:
  - Modules 07-08: Advanced agentic features
  - Integrate tools and memory

Week 3:
  - Module 09: Deployment
  - Mini-Project: Support Agent
```

### Advanced Track (Full Mastery)
```
Complete all modules in sequence
Customize each example for your use case
Build 2-3 projects from scratch
Contribute improvements to the tutorial
```

---

## 🎯 Module-by-Module Checklist

- [ ] **Module 01**: Understand RAG fundamentals
  - Read concepts
  - Answer quiz questions
  - Complete exercise

- [ ] **Module 02**: Identify RAG limitations
  - Study failure patterns
  - Complete analysis exercise

- [ ] **Module 03**: Learn agentic concepts
  - Understand 7 pillars
  - Design agentic flow

- [ ] **Module 04**: LangGraph overview
  - Build first graph
  - Understand state management

- [ ] **Module 05**: Master core components
  - Create nodes and edges
  - Implement routing

- [ ] **Module 06**: Build basic RAG
  - Set up vector store
  - Create working RAG system

- [ ] **Module 07**: Add agency
  - Implement ReAct pattern
  - Add self-validation

- [ ] **Module 08**: Integrate tools
  - Add external tools
  - Implement memory

- [ ] **Module 09**: Deploy and evaluate
  - Create FastAPI app
  - Run evaluations

- [ ] **Mini-Project**: Complete support agent
  - Implement full system
  - Test thoroughly
  - Deploy (optional)

---

## 💡 Tips for Success

### Learning Tips
✅ **Read first, code second**: Understand concepts before implementing  
✅ **Run all examples**: Type them out, don't copy-paste  
✅ **Modify examples**: Change parameters, see what breaks  
✅ **Take notes**: Document your learnings  
✅ **Ask questions**: Comment unclear sections  

### Coding Tips
✅ **Use type hints**: Makes debugging easier  
✅ **Log everything**: Track what your agent is doing  
✅ **Test incrementally**: Don't build everything at once  
✅ **Handle errors**: Expect things to fail  
✅ **Version control**: Use git to track changes  

### Common Pitfalls to Avoid
❌ **Skipping fundamentals** (Modules 01-03)  
❌ **Not testing each component** individually  
❌ **Ignoring error messages** - they're helpful!  
❌ **Using production API keys** in experiments  
❌ **Not reading the state** during debugging  

---

## 🐛 Troubleshooting

### "ModuleNotFoundError"
```bash
# Solution: Reinstall dependencies
pip install -r requirements.txt --upgrade
```

### "OpenAI API Error"
```bash
# Solution: Check your API key
# 1. Verify .env file exists
# 2. Check key format: sk-...
# 3. Test: echo $OPENAI_API_KEY (Linux/Mac) or echo %OPENAI_API_KEY% (Windows)
```

### "ChromaDB Error"
```bash
# Solution: Create directory
mkdir chroma_db

# Or delete and recreate
rm -rf chroma_db
mkdir chroma_db
```

### "Import Error: langgraph"
```bash
# Solution: Update LangGraph
pip install --upgrade langgraph langchain langchain-openai
```

### Slow Performance
```python
# Solution: Reduce document count or use smaller model
# In retrieval: k=3 instead of k=10
# Model: gpt-3.5-turbo instead of gpt-4
```

---

## 📖 Recommended Reading Order

1. **Main README** (project overview)
2. **This Quick Start** (setup)
3. **Module 01** (RAG fundamentals)
4. Continue sequentially through modules
5. **Mini-Project** (capstone)

---

## 🎓 Additional Resources

### Official Documentation
- [LangGraph Docs](https://langchain-ai.github.io/langgraph/)
- [LangChain Docs](https://python.langchain.com/)
- [OpenAI API Docs](https://platform.openai.com/docs)

### Community
- [LangChain Discord](https://discord.gg/langchain)
- [GitHub Discussions](https://github.com/langchain-ai/langgraph/discussions)

### Related Papers
- [RAG Paper (2020)](https://arxiv.org/abs/2005.11401)
- [ReAct Paper (2022)](https://arxiv.org/abs/2210.03629)
- [Lost in the Middle (2023)](https://arxiv.org/abs/2307.03172)

---

## ✅ Success Criteria

You've successfully completed the tutorial when you can:

1. ✅ Explain RAG and its limitations
2. ✅ Describe what makes a system "agentic"
3. ✅ Build a LangGraph workflow from scratch
4. ✅ Implement state management and routing
5. ✅ Create a working RAG system
6. ✅ Add self-validation and refinement
7. ✅ Integrate external tools
8. ✅ Deploy an API endpoint
9. ✅ Evaluate system performance
10. ✅ Build a complete agentic RAG application

---

## 🎉 Ready to Start?

```bash
# Your journey begins here:
cd 01-introduction-to-rag
# Open README.md and start learning!
```

**Good luck, and enjoy building amazing agentic RAG systems!** 🚀

---

*Last Updated: October 2025*
