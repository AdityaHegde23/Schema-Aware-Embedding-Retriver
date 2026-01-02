# Schema-Aware Embedding Retriever

A sophisticated embedding system that understands database schemas, relationships, and semantics to enable intelligent retrieval of tables, columns, and metrics through natural language queries.

## Overview

This project implements a schema-aware embedding retriever that combines:
- **Text Embeddings**: Column descriptions, table names, metric definitions
- **Statistical Features**: Cardinality, numeric ranges, data distributions  
- **Graph Relationships**: Foreign key links, join patterns, co-occurrence

## Architecture

The system uses a hybrid embedding approach that concatenates multiple signal types:
```
embedding = concat(
    text_encoder(description),
    stats_encoder(statistics),
    graph_encoder(relationships)
)
```

## Quick Start

1. **Setup Environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run the API Server**
   ```bash
   uvicorn src.api.main:app --reload
   ```

3. **Query the System**
   ```bash
   curl -X POST "http://localhost:8000/retrieve" \
        -H "Content-Type: application/json" \
        -d '{"question": "show me products with low repeat purchase rate"}'
   ```

## Project Structure

```
├── data/
│   ├── raw/              # Original schema and sample data
│   └── processed/        # Generated embeddings and indices
├── src/
│   ├── core/            # Core embedding logic
│   ├── models/          # Data models and schemas
│   ├── services/        # Business logic services
│   └── api/             # FastAPI routes and endpoints
├── tests/               # Unit and integration tests
├── notebooks/           # Jupyter notebooks for exploration
└── docs/                # Documentation
```

## Features

- **Multi-Modal Embeddings**: Combines text, statistics, and graph signals
- **FAISS Vector Index**: Fast similarity search and retrieval
- **REST API**: Clean endpoints for natural language queries
- **Evaluation Suite**: Comprehensive metrics and ablation studies
- **Toy Semantic Layer**: Sample database with realistic relationships

## Technology Stack

- **Backend**: FastAPI with async support
- **Embeddings**: Sentence Transformers + custom encoders
- **Vector DB**: FAISS with optimized indexing
- **ML Framework**: PyTorch for neural components
- **Data Processing**: Pandas + NetworkX for graph operations

## API Endpoints

### POST /retrieve
Retrieve relevant schema elements for a natural language question.

**Request:**
```json
{
  "question": "show me products with low repeat purchase rate",
  "top_k": 10
}
```

**Response:**
```json
{
  "tables": [...],
  "columns": [...], 
  "metrics": [...],
  "scores": [...]
}
```

## Development

Run tests:
```bash
pytest tests/
```

Start Jupyter notebook:
```bash
jupyter lab notebooks/
```

## Evaluation

The system includes comprehensive evaluation metrics:
- **Precision@K**: Accuracy of top-k results
- **Recall@K**: Coverage of relevant elements
- **Ablation Studies**: Component-wise performance analysis






