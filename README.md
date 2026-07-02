# Redrob AI – Intelligent Candidate Discovery & Ranking System

## Overview

Redrob AI is a backend-first MVP developed for the **Redrob Intelligent Candidate Discovery & Ranking Challenge**. The goal of this project is to build an efficient, explainable, and production-ready candidate ranking system capable of evaluating thousands of candidate profiles against a given job description. Rather than relying on large language models or expensive online inference, the system focuses on structured data processing, rule-based intelligence, and transparent scoring to identify the most suitable candidates.

The application is designed around a modular architecture where each component is responsible for a single stage of the ranking pipeline. A job description is parsed into structured requirements, candidate profiles are loaded from the provided dataset, meaningful features are extracted, multiple scoring dimensions are evaluated, and the highest-ranked candidates are returned with concise, evidence-based explanations. Finally, the system generates a submission file that complies with the official hackathon specification.

---

# Project Architecture

The backend follows a service-oriented architecture to keep the codebase modular, maintainable, and easy to extend. Business logic is completely separated from API routes, allowing future improvements such as semantic retrieval, embeddings, or machine learning models to be integrated without major refactoring.

```
redrob-ai-project/
│
├── main.py
├── pyproject.toml
│
├── app/
│   ├── application.py
│   ├── api/
│   ├── core/
│   ├── models/
│   ├── schemas/
│   ├── services/
│   └── utils/
│
├── data/
├── test/
├── logs/
└── output/
```

The **api** package exposes FastAPI endpoints, while the **services** package contains the complete business logic for loading candidates, parsing job descriptions, extracting features, scoring candidates, generating explanations, and exporting submission files. Internal models and API schemas are isolated to maintain a clean separation between application logic and request or response validation.

---

# Technology Stack

The project is built using **Python 3.11** with **FastAPI** as the web framework. **Pydantic v2** is used for request validation and strongly typed data models, while **Polars** provides high-performance data processing for large candidate datasets. **RapidFuzz** enables efficient fuzzy skill matching, **python-docx** is used to parse the provided job description documents, **NumPy** supports numerical computations, and **Loguru** manages structured application logging. Dependency management is handled entirely through **UV**, providing a fast and reproducible development environment.

---

# How the System Works

The ranking pipeline begins by loading the provided candidate dataset into memory during application startup. During development the system uses the smaller `sample_candidates.json` dataset, while production runs operate on the complete `candidates.jsonl` file.

Once a ranking request is received, the job description is parsed into structured requirements such as required skills, preferred skills, experience range, location preferences, work mode, and hiring constraints. These structured requirements are then compared against every candidate profile.

The feature extraction stage converts raw candidate information into structured attributes including years of experience, relevant technical skills, education, recruiter engagement metrics, GitHub activity, notice period, relocation preference, profile completeness, and other behavioral signals provided within the challenge dataset.

The scoring engine evaluates each candidate across multiple independent dimensions including skill relevance, professional experience, behavioral signals, education, hiring constraints, and profile consistency. Each component contributes to a weighted final score that determines the overall ranking.

Finally, the highest ranked candidates are selected, concise factual explanations are generated for each ranking decision, and the results are exported into a CSV file matching the official submission specification.

---

# Scoring Strategy

Instead of relying on a single matching score, the MVP evaluates candidates across multiple dimensions. Technical skill alignment receives the highest weight, followed by relevant professional experience. Behavioral signals such as recruiter engagement, profile completeness, interview completion rate, and GitHub activity contribute additional context when determining candidate quality.

The ranking engine also considers hiring constraints including notice period, work mode preferences, relocation willingness, and salary expectations where applicable. Basic consistency checks help identify suspicious profiles by detecting impossible timelines, unrealistic experience claims, or inconsistencies between reported skills and overall work history.

This approach produces rankings that are both explainable and deterministic while remaining lightweight enough to satisfy the competition's runtime constraints.

---

# API

The backend exposes a small REST API that serves as the foundation for the future frontend application.

The root endpoint provides a simple health check along with information about the currently loaded dataset. The ranking endpoint executes the complete candidate ranking pipeline and returns the highest ranked candidates together with score breakdowns and explanations. Individual candidate profiles can also be retrieved through a dedicated endpoint for debugging and future UI integration.

Interactive API documentation is automatically available through Swagger UI and ReDoc whenever the application is running.

---

# Configuration

Application settings are managed through environment variables using **Pydantic Settings**. Candidate datasets, logging behaviour, scoring weights, server configuration, and default ranking parameters can all be overridden without modifying the source code. This keeps the backend flexible for both development and production environments.

---

# Development Workflow

The project is being developed incrementally in clearly defined modules. Each module introduces a new stage of the ranking pipeline while keeping the application in a working state throughout development.

The initial modules focus on project setup, candidate loading, job description parsing, feature extraction, and the scoring engine. Subsequent modules introduce ranking, explanation generation, submission generation, API integration, testing, and final cleanup.

This iterative workflow keeps the codebase stable, simplifies testing, and makes future enhancements significantly easier.

---

# Running the Project

The project uses **UV** for dependency management and virtual environment creation.

After cloning the repository, create a virtual environment using `uv venv`, activate it, and install all required dependencies using `uv add`. Once the environment is ready, start the FastAPI server using Uvicorn. The interactive Swagger documentation will be available at `/docs`, while ReDoc documentation can be accessed at `/redoc`.

---

# Testing

Every core service is designed to be tested independently. Development initially targets the provided sample dataset to enable rapid iteration and debugging before scaling to the complete challenge dataset. Individual test files verify candidate loading, job description parsing, feature extraction, scoring logic, and future ranking functionality.

---

# Current Status

The backend is currently under active development as an MVP for the Redrob Hackathon. The foundational modules responsible for project setup, candidate loading, job description parsing, feature extraction, and scoring are prioritized first, followed by ranking, explanation generation, submission generation, complete API integration, and testing.

The architecture has been intentionally designed to support future enhancements such as semantic search, embedding-based retrieval, hybrid ranking, learning-to-rank models, and vector databases without requiring significant changes to the existing codebase.

---

# Future Enhancements

Although the current implementation focuses on a lightweight rule-based MVP, the architecture is intentionally extensible. Future versions may integrate semantic embeddings, FAISS-based retrieval, hybrid ranking strategies, machine learning scoring models, recruiter feedback loops, and advanced candidate explainability while preserving the existing modular design.

---

# License

This project was developed as part of the **Redrob Intelligent Candidate Discovery & Ranking Hackathon** and is intended for educational and evaluation purposes.