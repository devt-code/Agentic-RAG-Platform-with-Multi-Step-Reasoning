# Agentic RAG Platform with Multi-Step Reasoning

A comprehensive Retrieval-Augmented Generation system with agentic workflows, multi-step reasoning, knowledge graph integration, automated evaluation, and fine-tuned embeddings.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        React Frontend                           │
│  Chat UI │ Document Manager │ Evaluation Dashboard │ Admin      │
└──────────────────────────┬──────────────────────────────────────┘
                           │ REST API
┌──────────────────────────┴──────────────────────────────────────┐
│                     FastAPI Backend                              │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │              Agent Orchestrator                          │    │
│  │  ┌──────────┐ ┌───────────┐ ┌────────────┐             │    │
│  │  │ Intent   │ │ Query     │ │ Chain of   │             │    │
│  │  │ Analysis │ │ Decompose │ │ Thought    │             │    │
│  │  └──────────┘ └───────────┘ └────────────┘             │    │
│  │  ┌──────────┐ ┌───────────┐ ┌────────────┐             │    │
│  │  │ Self     │ │ Tool      │ │ Response   │             │    │
│  │  │Reflection│ │ Execution │ │ Generation │             │    │
│  │  └──────────┘ └───────────┘ └────────────┘             │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────────┐     │
│  │ RAG Pipeline │  │  Graph RAG   │  │   Evaluation      │     │
│  │ • Retriever  │  │ • KG Builder │  │ • Synthetic Gen   │     │
│  │ • Reranker   │  │ • Entity Ext │  │ • Metrics Suite   │     │
│  │ • Generator  │  │ • Graph Query│  │ • Auto Evaluator  │     │
│  │ • Hybrid     │  │ • Path Find  │  │                   │     │
│  └──────┬───────┘  └──────┬───────┘  └───────────────────┘     │
│         │                  │                                     │
│  ┌──────┴──────────────────┴────────────────────────────────┐   │
│  │                PostgreSQL + pgvector                       │   │
│  │  Documents │ Chunks+Embeddings │ KG Entities │ Relations  │   │
│  └───────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

## Features

### Agentic RAG

- **Intent Analysis**: LLM determines the best approach for each query
- **Dynamic Tool Selection**: Automatically chooses between knowledge base search, web search, calculator, and code execution
- **Clarification Requests**: Asks follow-up questions when queries are ambiguous

### Multi-Step Reasoning

- **Query Decomposition**: Breaks complex multi-hop questions into manageable sub-queries
- **Chain of Thought**: Step-by-step reasoning with explicit thought-action-observation cycles
- **Dependency-Aware Execution**: Sub-queries respect dependencies for sequential reasoning

### Self-Reflection & Self-Correction

- **Answer Critique**: Automatically evaluates generated answers for quality
- **Iterative Improvement**: Multiple correction cycles until quality threshold is met
- **Fact Verification**: Cross-references claims against source context
- **Confidence Scoring**: Provides calibrated confidence estimates

### Graph RAG

- **Automatic KG Construction**: Extracts entities and relations from documents using LLM
- **Entity Embedding**: Vector search over knowledge graph entities
- **Graph Traversal**: Multi-hop neighborhood exploration
- **Path Finding**: Discover connections between concepts
- **Context Augmentation**: Enriches RAG answers with relationship information

### Advanced Retrieval

- **Hybrid Search**: Combines semantic (vector) and keyword (BM25-style) search
- **Query Expansion**: Generates alternative queries for better recall
- **MMR (Maximal Marginal Relevance)**: Diverse result sets
- **Reciprocal Rank Fusion**: Combines multiple retrieval strategies
- **Cross-Encoder Reranking**: LLM-based relevance scoring for precision

### Evaluation Framework

- **Synthetic Data Generation**: Auto-generates Q&A pairs from your documents
  - Factual, reasoning, multi-hop, comparison, and unanswerable question types
- **Comprehensive Metrics**: Faithfulness, relevancy, correctness, context precision/recall, hallucination detection
- **Automated Pipeline**: End-to-end evaluation runs with detailed reports

### Fine-Tuned Embeddings

- **Contrastive Learning**: Generate training data using document-based, query-based, and hard-negative strategies
- **Triplet Loss Training**: Fine-tune sentence-transformer models on domain data
- **Model Management**: Track, evaluate, and compare fine-tuned models

### Tool Integration

- **Calculator**: Safe mathematical expression evaluation
- **Code Executor**: Sandboxed Python code execution
- **Web Search**: Real-time web search via Tavily API
- **Text Summarizer**: LLM-powered summarization

## Tech Stack

| Component         | Technology                                             |
| ----------------- | ------------------------------------------------------ |
| Backend API       | FastAPI, Python 3.11+                                  |
| LLM Orchestration | LangChain, LangGraph                                   |
| LLM Providers     | OpenAI (GPT-4o), Anthropic (Claude)                    |
| Vector Database   | PostgreSQL + pgvector                                  |
| Embeddings        | OpenAI `text-embedding-3-small`, Sentence Transformers |
| Knowledge Graph   | NetworkX, PostgreSQL                                   |
| Evaluation        | Custom framework (RAGAS-inspired)                      |
| Fine-tuning       | PyTorch, Sentence Transformers                         |
| Frontend          | React 18, TypeScript, Tailwind CSS, Vite               |
| State Management  | Zustand                                                |
| Containerization  | Docker, Docker Compose                                 |

## Quick Start

### Prerequisites

- Docker & Docker Compose
- Node.js 20+
- Python 3.11+
- OpenAI API key (and/or Anthropic API key)

### 1. Clone and Configure

```bash
cd RAG_Project
cp .env.example .env
# Edit .env with your API keys
```

### 2. Start with Docker Compose

```bash
# Start all services (PostgreSQL, Redis, Backend, Frontend)
docker-compose up -d

# The application will be available at:
# Frontend: http://localhost:5173
# Backend API: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

### 3. Manual Setup (Development)

**Database:**

```bash
# Start PostgreSQL and Redis
docker-compose up -d postgres redis
```

**Backend:**

```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Start the API server
uvicorn app.main:app --reload --port 8000
```

**Frontend:**

```bash
cd frontend
npm install
npm run dev
```

## API Endpoints

### Chat

| Method | Endpoint                                | Description                  |
| ------ | --------------------------------------- | ---------------------------- |
| POST   | `/api/chat/`                            | Send a message (agentic RAG) |
| POST   | `/api/chat/stream`                      | Stream response via SSE      |
| GET    | `/api/chat/conversations`               | List conversations           |
| GET    | `/api/chat/conversations/{id}/messages` | Get messages                 |
| DELETE | `/api/chat/conversations/{id}`          | Delete conversation          |

### Documents

| Method | Endpoint                          | Description                   |
| ------ | --------------------------------- | ----------------------------- |
| POST   | `/api/documents/`                 | Create document from text     |
| POST   | `/api/documents/upload`           | Upload file (PDF, DOCX, etc.) |
| GET    | `/api/documents/`                 | List all documents            |
| GET    | `/api/documents/{id}`             | Get document details          |
| DELETE | `/api/documents/{id}`             | Delete document               |
| POST   | `/api/documents/search`           | Search knowledge base         |
| POST   | `/api/documents/{id}/build-graph` | Build KG for document         |

### Evaluation

| Method | Endpoint                             | Description                |
| ------ | ------------------------------------ | -------------------------- |
| POST   | `/api/evaluation/run`                | Run evaluation pipeline    |
| POST   | `/api/evaluation/generate-synthetic` | Generate test Q&A pairs    |
| POST   | `/api/evaluation/evaluate-custom`    | Evaluate with custom pairs |
| GET    | `/api/evaluation/runs`               | List evaluation runs       |
| GET    | `/api/evaluation/runs/{id}`          | Get run details            |

### Admin

| Method | Endpoint                      | Description            |
| ------ | ----------------------------- | ---------------------- |
| GET    | `/api/admin/stats`            | System statistics      |
| GET    | `/api/admin/health`           | Health check           |
| POST   | `/api/admin/fine-tune`        | Fine-tune embeddings   |
| GET    | `/api/admin/fine-tune/models` | List fine-tuned models |
| GET    | `/api/admin/graph/stats`      | Knowledge graph stats  |
| POST   | `/api/admin/graph/build-all`  | Build KG from all docs |

## Project Structure

```
RAG_Project/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entry point
│   │   ├── config.py               # Configuration management
│   │   ├── models/
│   │   │   ├── database.py         # SQLAlchemy models
│   │   │   └── schemas.py          # Pydantic schemas
│   │   ├── core/
│   │   │   ├── llm.py              # LLM provider abstraction
│   │   │   ├── embeddings.py       # Embedding management
│   │   │   ├── vector_store.py     # pgvector operations
│   │   │   └── document_processor.py
│   │   ├── rag/
│   │   │   ├── retriever.py        # Multi-strategy retrieval
│   │   │   ├── generator.py        # Context-aware generation
│   │   │   ├── query_decomposer.py # Multi-hop decomposition
│   │   │   └── reranker.py         # Cross-encoder reranking
│   │   ├── agents/
│   │   │   ├── orchestrator.py     # Main agent brain
│   │   │   ├── tools.py            # Tool registry
│   │   │   ├── reasoning.py        # Chain of thought
│   │   │   └── self_reflection.py  # Self-correction
│   │   ├── graph_rag/
│   │   │   ├── entity_extractor.py # NER + relation extraction
│   │   │   ├── knowledge_graph.py  # Graph CRUD + algorithms
│   │   │   └── graph_retriever.py  # Graph-enhanced retrieval
│   │   ├── evaluation/
│   │   │   ├── synthetic_generator.py
│   │   │   ├── metrics.py          # RAG quality metrics
│   │   │   └── evaluator.py        # Evaluation pipeline
│   │   ├── fine_tuning/
│   │   │   ├── contrastive_learning.py
│   │   │   └── embedding_trainer.py
│   │   └── api/routes/
│   │       ├── chat.py
│   │       ├── documents.py
│   │       ├── evaluation.py
│   │       └── admin.py
│   ├── requirements.txt
│   ├── Dockerfile
│   └── init.sql
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/
│   │   │   ├── ChatMessage.tsx
│   │   │   ├── ChatInput.tsx
│   │   │   └── Sidebar.tsx
│   │   ├── pages/
│   │   │   ├── ChatPage.tsx
│   │   │   ├── DocumentsPage.tsx
│   │   │   ├── EvaluationPage.tsx
│   │   │   └── AdminPage.tsx
│   │   ├── hooks/useChat.ts
│   │   ├── services/api.ts
│   │   └── styles/index.css
│   ├── package.json
│   └── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## Usage Guide

### 1. Add Documents

Upload PDFs, DOCX files, or paste text directly. Documents are automatically chunked, embedded, and indexed.

### 2. Build Knowledge Graph (Optional)

Click the graph icon on any document to extract entities and relationships. This enables relationship-aware retrieval.

### 3. Chat with Your Data

Ask questions in the chat. The agent will:

- Analyze your query complexity
- Search the knowledge base
- Use tools if needed (calculator, web search, code execution)
- Self-reflect and improve the answer
- Provide sources and reasoning steps

### 4. Evaluate Quality

Run automated evaluations to measure:

- **Faithfulness**: Are answers grounded in context?
- **Relevancy**: Do answers address the question?
- **Correctness**: Are answers factually accurate?
- **Precision**: Are retrieved chunks relevant?

### 5. Fine-tune Embeddings

Train domain-specific embeddings using contrastive learning for improved retrieval on your specific data.

## Configuration

Key configuration options in `.env`:

| Variable               | Description                            | Default                  |
| ---------------------- | -------------------------------------- | ------------------------ |
| `LLM_PROVIDER`         | LLM provider (`openai` or `anthropic`) | `openai`                 |
| `LLM_MODEL`            | Model name                             | `gpt-4o`                 |
| `EMBEDDING_MODEL`      | Embedding model                        | `text-embedding-3-small` |
| `CHUNK_SIZE`           | Document chunk size (tokens)           | `512`                    |
| `CHUNK_OVERLAP`        | Overlap between chunks                 | `50`                     |
| `MAX_AGENT_ITERATIONS` | Max agent reasoning steps              | `10`                     |
# Agentic-RAG-Platform-with-Multi-Step-Reasoning
