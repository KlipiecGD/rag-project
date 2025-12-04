# IFC Annual Report 2024 - RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system for querying the IFC Annual Report 2024, featuring multiple approaches from basic text retrieval to advanced multimodal systems with tables, images, and various vector store backends.

## 🎯 Recommended Application

**Best Choice: `apps/app_multimodal_tables_and_images.py` or `apps/app_multimodal_tables_and_images_with_filters.py`**

This application achieved the highest evaluation scores (Final Score: 0.8495) by combining:
- Semantic text chunking
- LLM-generated table summaries with full markdown in metadata
- LLM-generated image descriptions with base64 data in metadata
- Simple retriever with k=5
- Temperature=0.0 for deterministic responses

See the [Evaluation Report](documents/evaluation_report.md) for detailed performance comparisons.

---

## 🛠️ Technologies Used

### Core Frameworks & Libraries

**LLM & Embeddings:**
- **Google Gemini** - Gemini 2.5 Flash, Gemini 2.0 Flash Exp, Gemini 1.5 Pro
- **Vertex AI Embeddings** - `gemini-embedding-001`
- **Google GenAI SDK** - Python client for Gemini models

**RAG Framework:**
- **LangChain** - Core RAG orchestration and document processing
- **LangChain Community** - Additional integrations and tools

**Vector Stores:**
- **Chroma** - Primary vector database for semantic search
- **Qdrant** - Used for ColPali multivector retrieval
- **Redis** - Document store for MultiVectorRetriever pattern

**Document Processing:**
- **PyPDF** - PDF parsing
- **PDFMiner** - Advanced PDF text extraction
- **PyMuPDF (fitz)** - PDF rendering and manipulation
- **pdfplumber** - Table extraction from PDFs
- **pdf2image** - PDF to image conversion
- **Unstructured** - Image extraction with context
- **Pillow (PIL)** - Image processing

**Retrieval & Reranking:**
- **FlashrankRerank** - Cross-encoder reranking with `ms-marco-MiniLM-L-12-v2`
- **ColPali** - Multivector visual document retrieval (experimental)

**Evaluation:**
- **RAGAS** - RAG evaluation framework
  - Faithfulness (groundedness)
  - Context Recall (retrieval quality)
  - Answer Relevancy (response quality)

**Observability & Tracing:**
- **Langfuse** - LLM application observability and tracing
- Custom jailbreak detection with pattern matching

**Web Interface:**
- **Streamlit** - Interactive web applications for all RAG variants

**Data Processing:**
- **Pandas** - Data manipulation and table processing
- **PyYAML** - Configuration management
- **Pydantic** - Data validation and structured outputs

**Utilities:**
- **python-dotenv** - Environment variable management
- **tqdm** - Progress bars
- **matplotlib** - Visualization (for ColPali)

### Text Splitting Strategies

- **Recursive Character Text Splitter** - Baseline chunking with configurable overlap
- **Semantic Chunker** - Embedding-based semantic boundary detection

### Supported Models

**Language Models:**
- `gemini-2.5-flash` (recommended)

**Embedding Models:**
- `gemini-embedding-001`

**Vision Models:**
- `gemini-2.5-flash` (for table and image description generation)

**Reranking Models:**
- `ms-marco-MiniLM-L-12-v2` (FlashRank cross-encoder)

**ColPali Models:**
- `vidore/colpali-v1.2`
- `vidore/colpali-v1.3`

### Infrastructure Requirements

**Required Services:**
- Google Cloud Platform (Vertex AI enabled)
- Python 3.9+

**Optional Services:**
- Redis (for Redis-based multimodal apps)
- Qdrant (for ColPali visual retrieval)
- Langfuse (for observability)

---

## 📁 Project Structure

```
.
├── apps/                                    # Streamlit applications (Demo Apps)
│   ├── app.py                               # Base RAG (Text Only)
│   ├── app_with_filters.py                  # Base RAG (Text Only) + Metadata Filters
│   ├── app_multimodal_tables.py             # Multimodal RAG (Text + Tables)
│   ├── app_multimodal_tables_with_filters.py # Multimodal RAG (Text + Tables) + Filters
│   ├── app_multimodal_tables_and_images.py # ⭐ Multimodal RAG (Text + Tables + Images)
│   ├── app_multimodal_tables_and_images_with_filters.py # ⭐ Multimodal RAG (Text + Tables + Images) + Filters
│   ├── app_redis.py                        # Redis-based MultiVector RAG
│   └── app_redis_with_filters.py           # Redis-based MultiVector RAG + Filters
│
├── src/
│   ├── client/                             # Google GenAI client setup
│   │   └── client_setup.py
│   │
│   ├── colpali/                            # ColPali multivector retrieval logic
│   │   └── colpali_rag_system.py
│   │
│   ├── config/                             # Configuration management
│   │   ├── config.py
│   │   ├── config.yaml
│   │   └── safety_settings.py
│   │
│   ├── document_loader/                    # PDF loading utilities
│   │   └── document_loader.py
│   │
│   ├── document_store/                     # Redis document storage
│   │   ├── redis_store.py
│   │   └── utils.py
│   │
│   ├── evaluation/                         # RAGAS evaluation framework
│   │   └── ragas_evaluation.py
│   │
│   ├── llm_utils/                          # LLM helper functions
│   │   ├── build_context.py
│   │   ├── extract_metadata_from_query.py
│   │   ├── page_numbers_handler.py
│   │   ├── prepare_multimodal_content.py
│   │   └── streaming.py
│   │
│   ├── logging_utils/                      # Logging configuration
│   │   └── logger.py
│   │
│   ├── preprocessing/                      # Document processing
│   │   ├── images_extractor.py
│   │   ├── metadata_modification.py
│   │   ├── recursive_text_splitter.py
│   │   ├── semantic_text_splitter.py
│   │   └── tables_extractor.py
│   │
│   ├── prompts/                            # Prompt templates
│   │   ├── prompts.yaml
│   │   └── prompts_loader.py
│   │
│   ├── rag/                                # Query execution functions
│   │   ├── query.py
│   │   ├── multimodal_query_tables.py
│   │   ├── multimodal_query_tables_and_images.py
│   │   └── multimodal_query_redis.py
│   │
│   ├── structured_outputs/                 # Pydantic models
│   │   └── outputs.py
│   │
│   ├── tracing/                            # Langfuse observability
│   │   └── langfuse_client.py
│   │
│   └── vectorstore/                        # Vector store implementations
│       ├── vector_store.py                 
│       ├── retriever.py                    
│       ├── multimodal_redis_rag.py         
│       ├── multimodal_retriever_with_tables.py 
│       └── multimodal_retriever_with_tables_and_images.py 
│
├── documents/                              # Data files
│   ├── ifc-annual-report-2024-financials.pdf # 📄 Source PDF document
│   ├── RAG_evaluation_dataset.csv          # 📝 Evaluation dataset
│   └── evaluation_report.md                 # 📊 Detailed evaluation results
│
├── model_evaluation_results/               # Evaluation outputs & plots
│   ├── base_models/
│   ├── simple_tables_extraction/
│   ├── tables_as_metadata/
│   ├── tables_and_images_as_metadata/
│   ├── tables_and_images_redis/
│   ├── other_vector_stores_tables_as_metadata/
│   └── colpali_models/
│
├── .env                                    # Environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📂 Directory Descriptions

### `apps/`
Contains all Streamlit web applications for different RAG approaches. Each app provides an interactive chat interface with configurable settings (model, temperature, retrieval parameters).

### `src/client/`
Handles Google Vertex AI client initialization for Gemini models.

### `src/colpali/`
Implements ColPali-based visual document retrieval using multivector embeddings and Qdrant.

### `src/config/`
Centralized configuration management via YAML files, including safety settings and all system parameters.

### `src/document_loader/`
PDF loading utilities supporting PyPDF, PDFMiner, and PyMuPDF with optional table extraction.

### `src/document_store/`
Redis-based document storage with pickle serialization for multimodal documents (text, tables, images).

### `src/evaluation/`
RAGAS-based evaluation framework measuring Faithfulness, Context Recall, and Answer Relevancy.

### `src/llm_utils/`
Helper functions for context building, metadata extraction, streaming responses, and multimodal content preparation.

### `src/preprocessing/`
Document processing pipeline including:
- Text splitting (recursive and semantic)
- Table extraction with LLM summaries
- Image extraction with vision-based descriptions
- Metadata enrichment (sections, page numbers)

### `src/prompts/`
YAML-based prompt templates for different RAG scenarios.

### `src/rag/`
Query execution logic for various RAG configurations (basic, multimodal with tables, multimodal with images, Redis-based).

### `src/structured_outputs/`
Pydantic models for structured data extraction (e.g., query filters).

### `src/tracing/`
Langfuse integration for observability, including jailbreak detection.

### `src/vectorstore/`
Vector store implementations:
- Chroma for basic and multimodal retrieval
- Redis + MultiVectorRetriever for complex multimodal scenarios
- Retriever factories with optional reranking and metadata filters

### `documents/`
Contains the source PDF, evaluation dataset, and comprehensive evaluation report with visualizations.

### `model_evaluation_results/`
Stores evaluation outputs, metrics, and performance plots for all tested configurations.

---

## 📦 Installation

### 1. Install Python Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Upgrade pip
pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt
```

### 2. Install System Dependencies

#### **For PDF Processing (poppler - required by pdf2image):**

```bash
# macOS
brew install poppler

# Ubuntu/Debian
sudo apt-get install poppler-utils

# Windows
# Download from: https://github.com/oschwartz10612/poppler-windows/releases
```

#### **For Image Extraction (tesseract - required by unstructured):**

```bash
# macOS
brew install tesseract

# Ubuntu/Debian
sudo apt-get install tesseract-ocr

# Windows
# Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
```

### 3. Authenticate with Google Cloud

```bash
# Authenticate for Google Cloud services (Vertex AI)
gcloud auth application-default login
```

### 4. Set Up Environment Variables

Create a `.env` file in the project root:

```bash
# Google Cloud Configuration
GCP_PROJECT_ID=your-project-id
GCP_LOCATION=us-central1

# Langfuse (Optional - for tracing/observability)
LANGFUSE_PUBLIC_KEY=your-public-key
LANGFUSE_SECRET_KEY=your-secret-key
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 5. Optional: Set Up External Services

#### **For Redis-based apps:**
```bash
# Start Redis server
redis-server

# Or via Docker
docker run -d -p 6379:6379 redis:latest
```

#### **For ColPali apps:**
```bash
# Start Qdrant vector database
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant
```

---

## 🚀 Running Applications

```bash
# Run any Streamlit app
streamlit run apps/<app_name>.py

# Example: Run the recommended multimodal app
streamlit run apps/app_multimodal_tables_and_images.py
```

---

## 🚀 Application Guide

### 1. Basic RAG Applications

#### `app.py` - Simple Text-Only RAG
**Description:** Baseline system with text chunking and basic retrieval.

**Run:**
```bash
streamlit run apps/app.py
```

**Features:**
- Semantic or recursive text splitting
- Simple or reranked retrieval
- Configurable k and temperature

---

#### `app_with_filters.py` - RAG with Metadata Filters
**Description:** Adds automatic query-based filtering by page numbers and sections.

**Run:**
```bash
streamlit run apps/app_with_filters.py
```

**Example Queries:**
- "What's in Section III on pages 20-30?"
- "Find information in Section 2"

---

### 2. Multimodal RAG Applications

#### `app_multimodal_tables.py` - RAG with Tables
**Description:** Extracts tables, generates LLM summaries, stores full markdown in metadata.

**Run:**
```bash
streamlit run apps/app_multimodal_tables.py
```

**Features:**
- Table extraction with pdfplumber
- LLM-generated summaries for retrieval
- Full table markdown/CSV in metadata

---

#### `app_multimodal_tables_with_filters.py`
**Description:** Adds query-based filtering to table-enabled RAG.

**Run:**
```bash
streamlit run apps/app_multimodal_tables_with_filters.py
```

---

#### ⭐ `app_multimodal_tables_and_images.py` - **RECOMMENDED**
**Description:** Complete multimodal system with text, tables, and images. Achieved best evaluation scores.

**Run:**
```bash
streamlit run apps/app_multimodal_tables_and_images.py
```

**Features:**
- Text semantic chunking
- Table extraction with LLM summaries + markdown metadata
- Image extraction with vision-based descriptions + base64 metadata
- Optional: Include actual images in prompts (vision model required)

**Evaluation Results:**
- Faithfulness: 0.9941
- Answer Relevancy: 0.8443
- Context Recall: 0.8529
- **Final Score: 0.8495** (highest across all configurations)

---

#### ⭐  `app_multimodal_tables_and_images_with_filters.py`
**Description:** Adds automatic query filtering to the recommended multimodal system.

**Run:**
```bash
streamlit run apps/app_multimodal_tables_and_images_with_filters.py
```

---

### 3. Redis-Based Multimodal RAG

#### `app_redis.py` - Redis + MultiVectorRetriever
**Description:** Uses Redis as document store with MultiVectorRetriever for efficient multimodal retrieval.

**Prerequisites:**
```bash
# Start Redis
redis-server

# Or via Docker
docker run -d -p 6379:6379 redis:latest
```

**Run:**
```bash
streamlit run apps/app_redis.py
```

**Features:**
- Summaries indexed in Chroma
- Full documents (text, tables with markdown, images with base64) stored in Redis
- Efficient retrieval with MultiVectorRetriever

---

#### `app_redis_with_filters.py`
**Description:** Redis-based multimodal RAG with automatic query filtering.

**Prerequisites:** Redis running on localhost:6379

**Run:**
```bash
streamlit run apps/app_redis_with_filters.py
```

---

### 4. ColPali Visual Retrieval (Experimental)

#### Prerequisites:
```bash
# Start Qdrant vector database
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant
```

**Description:** Experimental multivector retrieval using ColPali models (v1.2, v1.3) for visual document understanding.

**Note:** This approach showed promising visual understanding but didn't outperform metadata-based multimodal systems in overall evaluation. See `documents/evaluation_report.md` for details.

---

## 📊 Evaluation Results Summary

Comprehensive evaluation results are available in [`documents/evaluation_report.md`](documents/evaluation_report.md) and [`model_evaluation_results/`](model_evaluation_results/).

### Key Findings:

| Approach | Faithfulness | Answer Relevancy | Context Recall | Final Score |
|----------|--------------|------------------|----------------|-------------|
| **Multimodal (Tables + Images)** | **0.9941** | **0.8443** | **0.8529** | **0.8495** |
| Multimodal (Tables only) | 0.8971 | 0.8516 | 0.8235 | 0.8347 |
| Basic RAG (Semantic + Simple) | 0.9833 | 0.8685 | 0.7941 | 0.8239 |
| Redis Multimodal | 0.9491 | 0.7974 | 0.7500 | 0.7690 |

**Winner:** Multimodal system with tables and images stored as metadata achieved the best balance of faithfulness, relevancy, and recall.

---

## ⚙️ Configuration

All system parameters are managed in `src/config/config.yaml`:

```yaml
rag:
  model:
    name: "gemini-2.5-flash"
    embedding_model: "gemini-embedding-001"
    vision_model: "gemini-2.5-flash"
  retriever:
    mode: "normal"  # or "rerank"
    top_k: 5
  generator:
    temperature: 0.0
    max_output_tokens: 3000
```

---

## 🧪 Running Evaluations

```python
from src.evaluation.ragas_evaluation import RAGEvaluator

# Initialize evaluator
evaluator = RAGEvaluator(
    retriever_type="rerank",  # or "basic"
    dataset_path="./documents/RAG_evaluation_dataset.csv",
    collection_name="your_collection",
    persist_directory="./your_vectorstore"
)

# Run full evaluation pipeline
answers_df, ragas_df = evaluator.run_full_evaluation_multimodal_with_images()

# Save results
evaluator.save_results(ragas_df, output_path="./results.jsonl")
```

---
