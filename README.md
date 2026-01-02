# 🏦 Local AI Underwriting Agent

A privacy-focused, offline-first AI agent designed to automate the initial underwriting process for personal loans. This Proof of Concept (PoC) leverages **Small Language Models (SLMs)** running natively on Apple Silicon to analyze customer profiles against internal lending policies using RAG (Retrieval-Augmented Generation).

---

## 📖 Overview

This application acts as an intelligent assistant for credit underwriters. It solves the problem of manual policy verification by:
1.  **Ingesting** complex lending policy documents (PDF).
2.  **Reasoning** about a specific loan applicant's data against those policies.
3.  **Deciding** whether to Approve, Reject, or Review, providing strict logical explanations and citing policy violations.

**Key Features:**
* **RAG Architecture:** Uses Vector Search (ChromaDB) to ground hallucinations.
* **Strict JSON Output:** Structured decision data ready for downstream integration.

---

## 🏗 Architecture

The system follows a standard RAG pipeline:

```mermaid
graph LR
    A[User / PDF Policy] -->|Ingest| B(LangChain Splitter)
    B -->|Embed| C[(ChromaDB - Local)]
    D[Applicant Data] -->|Prompt| E{Underwriting Agent}
    C -->|Retrieve Context| E
    E -->|Inference (Qwen 2.5)| F[Decision JSON]