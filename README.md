# RAG_LAB_PROGRAMS
# CO1 – RAG Systems and Retrieval Engineering

## Overview

This section contains the CO1 laboratory experiments implemented using **Python, LlamaIndex, HuggingFace Embeddings and Gemini LLM** in Google Colab.

The experiments use five IPCC climate assessment reports as the document corpus to understand Naive Retrieval-Augmented Generation (RAG), retrieval failures, document chunking and context recall.

## Technologies Used

- Python
- Google Colab
- LlamaIndex
- HuggingFace Sentence Transformers
- BAAI/bge-small-en-v1.5
- Google Gemini API
- NumPy
- Pandas
- Matplotlib
- PDF document processing

## Dataset / Document Corpus

The experiments use the following IPCC reports:

1. IPCC AR6 Synthesis Report – Full Volume
2. IPCC AR6 Synthesis Report – Summary for Policymakers
3. IPCC AR6 Working Group I – Summary for Policymakers
4. IPCC AR6 Working Group II – Summary for Policymakers
5. IPCC AR6 Working Group III – Summary for Policymakers

## Experiment 1: Build a Naive RAG System and Demonstrate Five Failure Cases

**Objective:**

To implement a basic RAG pipeline using LlamaIndex and investigate common retrieval and generation limitations through five failure experiments.

**Implementation:**

1. Load and extract text from IPCC PDF documents.
2. Divide documents into smaller chunks.
3. Generate vector embeddings using HuggingFace.
4. Build a vector index using LlamaIndex.
5. Retrieve relevant document chunks based on user queries.
6. Generate answers using the Gemini language model.
7. Evaluate five deliberately introduced failure conditions.

**Failure Cases Investigated:**

| No. | Failure Case | Problem Investigated |
|---|---|---|
| 1 | Very Small Chunks | Loss of surrounding context |
| 2 | Very Large Chunks | Reduced retrieval precision |
| 3 | Low Top-K | Insufficient retrieved information |
| 4 | High Top-K | Retrieval of unnecessary information |
| 5 | Ambiguous Query | Difficulty identifying relevant context |

**Outcome:**

A working Naive RAG pipeline was implemented, and different retrieval configurations were examined to understand their limitations.

## Experiment 2: Diagnose Chunking Issues Using Context Recall

**Objective:**

To investigate how different chunking strategies influence retrieval quality and compare their performance using context recall.

**Chunking Strategies:**

1. **Fixed-Size Chunking:** Divides documents into predefined token-sized chunks with optional overlap.
2. **Sentence-Based Chunking:** Preserves sentence boundaries while dividing documents.
3. **Semantic Chunking:** Groups related content based on semantic similarity.

**Implementation:**

1. Load the IPCC document corpus.
2. Apply the three chunking strategies.
3. Generate embeddings for the resulting chunks.
4. Create separate vector indexes.
5. Retrieve relevant context using common evaluation questions.
6. Evaluate retrieved context using context recall.
7. Compare the results using tables and visualizations.

**Evaluation Metric:**

Context Recall measures how much of the required reference information is represented in the retrieved context.

**Outcome:**

The three chunking strategies were implemented and compared to understand their influence on contextual retrieval and RAG performance.

## RAG Pipeline Architecture

```text
       IPCC PDF Documents
                |
                v
        Document Loading
                |
                v
          Text Extraction
                |
                v
         Document Chunking
                |
                v
       HuggingFace Embeddings
                |
                v
          Vector Index
                |
                v
          User Query
                |
                v
       Relevant Chunk Retrieval
                |
                v
           Gemini LLM
                |
                v
        Generated Answer
```

## Installation

Install the required libraries in Google Colab:

```bash
pip install llama-index-core
pip install llama-index-readers-file
pip install llama-index-embeddings-huggingface
pip install llama-index-llms-google-genai
pip install sentence-transformers
pip install pypdf
pip install nest_asyncio
```

## API Configuration

A Google Gemini API key is required.

Generate a key from [Google AI Studio](https://aistudio.google.com/app/apikey).

Configure it securely in Google Colab:

```python
from getpass import getpass

GOOGLE_API_KEY = getpass("Enter Gemini API Key: ")
```

Do not upload API keys or other credentials to GitHub.

## Execution Environment

- Platform: Google Colab
- Language: Python
- Input: IPCC climate assessment PDF documents
- Embedding Model: BAAI/bge-small-en-v1.5
- Language Model: Gemini 3.5 Flash Lite

## Learning Outcomes

After completing these experiments:

- Understood the architecture and working of Naive RAG.
- Implemented document loading, chunking, embedding and retrieval.
- Investigated common RAG failure conditions.
- Understood the importance of chunk size and overlap.
- Compared fixed-size, sentence-based and semantic chunking.
- Evaluated retrieval quality using context recall.

## Conclusion

These CO1 experiments establish the fundamentals of Retrieval-Augmented Generation and demonstrate how document preprocessing, chunking strategies and retrieval parameters influence the quality of retrieved context and generated answers.

# CO2 – Hybrid Retrieval and Reranking

## Project
**ClimateLens – An AI-Powered Climate and Environmental Intelligence Assistant**

## Overview
This practical implements hybrid information retrieval and reranking techniques using climate-related documents and structured environmental datasets. It combines keyword-based retrieval with semantic retrieval to improve the relevance of retrieved information.

## Experiment 1: Hybrid Retrieval Using BM25, Dense Retrieval and RRF

### Aim
To implement hybrid retrieval by combining BM25 sparse retrieval and dense vector retrieval using Reciprocal Rank Fusion (RRF), and evaluate retrieval performance using NDCG.

### Concepts Used
- **BM25:** Keyword-based sparse retrieval.
- **Dense Retrieval:** Semantic retrieval using sentence embeddings.
- **Reciprocal Rank Fusion (RRF):** Combines rankings from multiple retrieval methods.
- **NDCG:** Measures the quality of ranked retrieval results.

### Dataset and Documents
The experiment uses the existing ClimateLens corpus:

**PDF Documents:**
1. IPCC AR6 Synthesis Report – Full Volume
2. IPCC AR6 Synthesis Report – Summary for Policymakers
3. IPCC AR6 Working Group I – Summary for Policymakers
4. IPCC AR6 Working Group II – Summary for Policymakers
5. IPCC AR6 Working Group III – Summary for Policymakers

**Structured Datasets:**
- NASA GISTEMP global temperature anomalies.
- World Bank forest area indicators.
- World Bank renewable energy indicators.
- World Bank PM2.5 indicators.
- World Bank greenhouse gas emissions indicators.

### Implementation Steps
1. Install the required Python packages.
2. Upload the PDF documents and SQLite database.
3. Extract text from PDF documents.
4. Convert structured database records into searchable text.
5. Divide PDF text into chunks with overlap.
6. Build a BM25 retrieval index.
7. Generate dense embeddings using Sentence Transformers.
8. Retrieve relevant documents using both methods.
9. Apply Reciprocal Rank Fusion to combine rankings.
10. Calculate and compare NDCG scores.

### Evaluation
Compare the NDCG scores of:
- BM25 retrieval
- Dense retrieval
- Hybrid retrieval using RRF

The comparison helps identify whether combining sparse and dense retrieval improves ranking quality.

---

## Experiment 2: Reranking Using BGE Cross-Encoder

### Aim
To improve retrieval relevance using a BGE cross-encoder reranker and evaluate performance before and after reranking.

### Concepts Used
- **Cross-Encoder:** Jointly evaluates a query and document.
- **BGE Reranker:** Assigns relevance scores to retrieved query-document pairs.
- **NDCG:** Evaluates ranking quality.
- **Evidence Coverage:** Measures how much of the expected reference evidence appears in retrieved results.

### Model Used
`BAAI/bge-reranker-base`

### Implementation Steps
1. Load the hybrid retrieval results from Experiment 1.
2. Initialize the pretrained BGE cross-encoder.
3. Select the top retrieved documents for each query.
4. Create query-document pairs.
5. Calculate relevance scores using the reranker.
6. Reorder documents based on relevance scores.
7. Calculate NDCG before and after reranking.
8. Compare evidence coverage and retrieval performance.
9. Visualize the evaluation results.

### Evaluation
Compare:
- NDCG before reranking.
- NDCG after reranking.
- Evidence coverage before and after reranking.

### Expected Learning Outcomes
- Understand sparse and dense retrieval techniques.
- Implement hybrid retrieval using RRF.
- Understand the role of cross-encoder reranking.
- Evaluate retrieval quality using NDCG.
- Analyse the effectiveness of different retrieval methods.

## Technologies Used
- Python
- Google Colab
- BM25
- Sentence Transformers
- BGE Cross-Encoder Reranker
- NumPy
- Pandas
- Matplotlib
- SQLite

## Conclusion
The experiments demonstrate hybrid retrieval and cross-encoder reranking using climate-related information. They provide practical understanding of combining keyword and semantic retrieval and evaluating document ranking quality.

**Note:** Actual NDCG and evidence-coverage values must be recorded from the experiment outputs. Performance improvement should only be claimed when supported by measured results.                                                                                                                                                                                                                                                                                                                              # CO3 – GraphRAG and Knowledge-Graph-Enhanced Retrieval

## Project
**ClimateLens – An AI-Powered Climate and Environmental Intelligence Assistant**

## Overview
This practical explores knowledge graph construction and GraphRAG using climate-related reports and structured environmental datasets. An LLM extracts entities and relationships from documents, which are stored in Neo4j. Graph-based retrieval is then compared with traditional Naive RAG for answering multi-hop questions.

## Experiment 1: Building a Knowledge Graph Using Neo4j and LLM-Based Extraction

### Aim
To construct a knowledge graph from climate-related documents and structured datasets using an LLM for entity and relationship extraction, and store the extracted information in Neo4j.

### Concepts Used
- **Knowledge Graph:** Represents information through entities and their relationships.
- **Entity Extraction:** Identifies important concepts, locations, indicators and other objects from text.
- **Relationship Extraction:** Identifies connections between extracted entities.
- **LLM-Based Extraction:** Uses a Large Language Model to convert unstructured text into structured knowledge.
- **Neo4j:** A graph database used to store and query nodes and relationships.

### Technologies and Tools
- Python
- Google Colab
- Neo4j AuraDB
- Gemini API
- Neo4j Python Driver
- PyPDF
- Pandas
- SQLite

### Dataset and Documents

**PDF Documents:**
1. IPCC AR6 Synthesis Report – Full Volume
2. IPCC AR6 Synthesis Report – Summary for Policymakers
3. IPCC AR6 Working Group I – Summary for Policymakers
4. IPCC AR6 Working Group II – Summary for Policymakers
5. IPCC AR6 Working Group III – Summary for Policymakers

**Structured Datasets:**
- NASA GISTEMP global temperature anomalies.
- World Bank forest area indicators.
- World Bank renewable energy indicators.
- World Bank PM2.5 indicators.
- World Bank greenhouse gas emissions indicators.

### Implementation Steps
1. Install the required Python packages.
2. Configure the Gemini API and Neo4j database connection.
3. Upload climate reports and the SQLite database.
4. Extract text from PDF documents.
5. Convert structured environmental records into text.
6. Divide the extracted content into smaller chunks.
7. Use Gemini to extract entities and relationships.
8. Convert extracted information into JSON format.
9. Create entity nodes and relationships in Neo4j.
10. Retrieve and display graph entities and relationships.

### Example Knowledge Graph
- Renewable Energy → reduces → Greenhouse Gas Emissions
- Climate Change → affects → Ecosystems
- India → has_indicator → Forest Area

*These are illustrative relationships; the actual graph should contain only relationships supported by the extracted source information.*

### Evaluation
Inspect the constructed knowledge graph by checking:
- Number of entities.
- Number of relationships.
- Extracted relationship examples.
- Source document and page references.

---

## Experiment 2: Comparing GraphRAG and Naive RAG on Multi-Hop Questions

### Aim
To compare GraphRAG and traditional Naive RAG for answering multi-hop climate-related questions and measure their retrieval and answer-quality performance.

### Concepts Used

**Naive RAG:**
Retrieves relevant text chunks using vector similarity and uses the retrieved evidence to generate answers.

**GraphRAG:**
Uses entities and relationships in a knowledge graph to retrieve connected information and support multi-hop reasoning.

**Multi-Hop Reasoning:**
Connects multiple pieces of information to answer questions involving more than one relationship or concept.

### Models and Tools
- Sentence Transformers – `all-MiniLM-L6-v2`
- Neo4j
- Gemini API
- Scikit-learn
- NumPy
- Pandas
- Matplotlib

### Implementation Steps
1. Use the knowledge graph constructed in Experiment 1.
2. Prepare climate-related multi-hop questions.
3. Generate document embeddings using Sentence Transformers.
4. Implement Naive RAG using cosine similarity.
5. Implement graph retrieval using Neo4j.
6. Retrieve relevant text chunks and graph relationships.
7. Generate answers using Gemini with the same model for both approaches.
8. Compare the generated answers.
9. Manually evaluate relevance, correctness, completeness and evidence support.
10. Calculate average answer-quality scores.
11. Visualize the comparison using a bar chart.

### Evaluation
Compare Naive RAG and GraphRAG based on:
- Retrieved evidence.
- Answer relevance.
- Factual correctness.
- Completeness.
- Evidence support.
- Average answer-quality score.

### Expected Learning Outcomes
- Understand knowledge graph construction.
- Perform entity and relationship extraction using LLMs.
- Store and retrieve graph information using Neo4j.
- Understand multi-hop reasoning.
- Implement graph-based retrieval.
- Compare GraphRAG with traditional Naive RAG.

## Technologies Used
- Python
- Google Colab
- Neo4j AuraDB
- Gemini API
- Sentence Transformers
- PyPDF
- SQLite
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Conclusion
The experiments demonstrate how knowledge graphs can represent relationships between climate-related concepts and support multi-hop information retrieval. GraphRAG and Naive RAG are compared to understand their strengths and limitations in answering climate-related questions.

**Note:** This practical uses a simplified Neo4j-based GraphRAG implementation with entity matching and two-hop relationship retrieval. It is not the complete Microsoft GraphRAG framework. Actual graph statistics and answer-quality scores should be recorded from execution.
