# PharmaSignal RAG

AI-powered pharmacovigilance platform that uses Retrieval-Augmented Generation (RAG), intelligent routing, and multi-agent orchestration to accelerate drug safety signal investigation using FDA adverse event data.

## Problem

Drug safety analysts spend significant time manually investigating adverse event reports across fragmented datasets.

PharmaSignal automates early safety signal triage by combining structured retrieval systems with AI reasoning.

## Features

- Intelligent routing across 4 AI strategies
  - Naive RAG
  - Intelligent RAG
  - Supervisor workflow
  - Multi-Agent orchestration

- Advanced retrieval pipeline
  - Query expansion
  - Parent-child chunking
  - Semantic reranking
  - Vector search

- Enterprise guardrails
  - Prompt injection protection
  - Medical advice prevention
  - Topic validation
  - Sensitive information filtering

## Architecture

User Query  
→ Guardrails  
→ Intelligent Router  
→ Retrieval Layer  
→ AI Processing Strategy  
→ Response Generation  

## Tech Stack

- Python
- OpenAI GPT-4o
- ChromaDB
- Gradio
- Google Colab
- RAG Pipeline

## Repository

```
Pharmacovigilance_RAG.ipynb
FAERS_Sample_Dataset.xlsx
```

## Setup

1. Upload notebook + dataset to Google Colab

2. Configure OpenAI API

```python
OPENAI_API_KEY="your-key"
```

3. Run notebook cells

4. Gradio generates a live public URL

Open the generated link and start querying.

## Example Questions

"What is the PRR for Drug X?"

"Compare safety signals across drugs"

"Give comprehensive safety profile"

## Impact

- Faster pharmacovigilance investigation
- Reduced manual analysis effort
- Improved retrieval precision
- Enterprise AI architecture demonstration

## Future Improvements

- Stateful memory
- Dynamic FAERS refresh
- Feedback-driven routing

---

**Ashish Malik**  
MBA + MS MIS | Product Manager  
AI Systems • Healthcare AI • Enterprise AI
