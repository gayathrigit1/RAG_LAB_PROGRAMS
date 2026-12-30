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

