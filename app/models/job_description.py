"""
models/job_description.py – Internal model for the parsed job description.

Populated by services/jd_parser.py and consumed by the feature extractor
and scoring engine.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class JobDescription(BaseModel):
    """
    Structured representation of the job description extracted from
    ``job_description.docx``.

    All fields that could not be extracted from the document are given
    sensible defaults so the rest of the pipeline can function without
    defensive None-checks everywhere.
    """

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------
    title: str = "Senior AI Engineer"
    company: str = "Redrob AI"

    # ------------------------------------------------------------------
    # Experience requirements
    # ------------------------------------------------------------------
    experience_min_years: float = Field(default=5.0, ge=0)
    experience_max_years: float = Field(default=9.0, ge=0)

    # ------------------------------------------------------------------
    # Location & logistics
    # ------------------------------------------------------------------
    preferred_locations: list[str] = Field(
        default_factory=lambda: ["Pune", "Noida", "India"]
    )
    open_to_relocation: bool = True
    preferred_work_mode: str = "hybrid"  # remote | hybrid | onsite | flexible

    # ------------------------------------------------------------------
    # Notice period preference
    # ------------------------------------------------------------------
    preferred_notice_days: int = 30   # sub-30 preferred, can buy out 30
    max_notice_days: int = 90         # beyond this, significant penalty

    # ------------------------------------------------------------------
    # Skills
    # ------------------------------------------------------------------
    required_skills: list[str] = Field(
        default_factory=lambda: [
            "Python",
            "embeddings",
            "vector database",
            "retrieval",
            "ranking",
            "NLP",
            "machine learning",
            "information retrieval",
        ]
    )
    preferred_skills: list[str] = Field(
        default_factory=lambda: [
            "fine-tuning",
            "LoRA",
            "QLoRA",
            "PEFT",
            "learning to rank",
            "XGBoost",
            "LLM",
            "transformer",
            "FAISS",
            "Milvus",
            "Pinecone",
            "Weaviate",
            "Qdrant",
            "Elasticsearch",
            "OpenSearch",
            "sentence-transformers",
            "BGE",
            "NDCG",
            "MRR",
            "A/B testing",
            "distributed systems",
            "PyTorch",
            "TensorFlow",
            "Hugging Face",
            "open source",
            "MLflow",
            "Weights & Biases",
            "recommendation systems",
            "search",
            "hybrid retrieval",
        ]
    )

    # ------------------------------------------------------------------
    # Education preferences
    # ------------------------------------------------------------------
    preferred_education_fields: list[str] = Field(
        default_factory=lambda: [
            "computer science",
            "machine learning",
            "artificial intelligence",
            "data science",
            "information technology",
            "electrical engineering",
            "mathematics",
            "statistics",
        ]
    )

    # ------------------------------------------------------------------
    # Negative signals from the JD (used to apply penalties)
    # ------------------------------------------------------------------
    # Companies considered pure services – penalty applied if entire
    # career history is only at these companies.
    disqualifying_companies: list[str] = Field(
        default_factory=lambda: [
            "TCS", "Infosys", "Wipro", "Accenture",
            "Cognizant", "Capgemini",
        ]
    )

    # Roles that strongly indicate a non-ML background
    non_ml_titles: list[str] = Field(
        default_factory=lambda: [
            "marketing manager",
            "operations manager",
            "hr manager",
            "accountant",
            "customer support",
            "sales executive",
            "content writer",
            "graphic designer",
            "civil engineer",
            "mechanical engineer",
            "business analyst",
            "project manager",
        ]
    )

    # ------------------------------------------------------------------
    # Industry preference
    # ------------------------------------------------------------------
    preferred_industries: list[str] = Field(
        default_factory=lambda: [
            "Software",
            "Technology",
            "AI",
            "Machine Learning",
            "Startup",
            "SaaS",
            "Product",
            "IT Services",
        ]
    )
