from datetime import datetime
from pydantic import BaseModel, Field, validator
from typing import Optional

# ---------------------------------------------------------
# Bronze Layer Schema (Raw Data)
# ---------------------------------------------------------
class BronzeSchema(BaseModel):
    id: str = Field(..., description="Unique identifier for the article")
    article: str = Field(..., description="Raw article text")
    abstract: str = Field(..., description="Raw abstract text")
    source_split: str = Field(default="unknown", description="Source of the data (e.g., train, test, val)")
    ingestion_ts: datetime = Field(default_factory=datetime.utcnow, description="Timestamp of data ingestion")

    @validator('id')
    def id_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('ID must not be empty')
        return v

    @validator('article')
    def article_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Article must not be empty')
        return v


# ---------------------------------------------------------
# Silver Layer Schema (Cleaned Data)
# ---------------------------------------------------------
class SilverSchema(BaseModel):
    id: str
    article_clean: str
    abstract_clean: str
    article_chars: int
    abstract_chars: int
    approx_tokens: int

    @validator('article_clean', 'abstract_clean')
    def clean_text_exists(cls, v):
        if not v or not v.strip():
            raise ValueError('Clean text exists constraint failed: text is empty')
        return v

    @validator('approx_tokens')
    def token_count_positive(cls, v):
        if v <= 0:
            raise ValueError('Token count must be > 0')
        return v


# ---------------------------------------------------------
# Gold Layer Schemas (Chunks and Summaries)
# ---------------------------------------------------------
class GoldChunkSchema(BaseModel):
    chunk_id: str
    id: str  # Foreign key to article
    chunk_text: str
    chunk_index: int
    approx_tokens: int

    @validator('approx_tokens')
    def chunk_token_budget(cls, v):
        # Example token budget, could be 512, 1024, etc.
        MAX_BUDGET = 2000
        if v > MAX_BUDGET:
            raise ValueError(f'Chunk exceeds the selected token budget of {MAX_BUDGET}')
        return v

class GoldSummarySchema(BaseModel):
    id: str  # Foreign key to article
    model: str
    prompt_version: str
    generated_summary: str
    latency_s: float
    input_tokens: int
    output_tokens: int

    @validator('id', 'prompt_version')
    def must_link_to_article_and_prompt(cls, v):
        if not v or not v.strip():
            raise ValueError('Generated summary must link to one article and one prompt version')
        return v


# ---------------------------------------------------------
# Benchmark Schema (Model Evaluation)
# ---------------------------------------------------------
class BenchmarkSchema(BaseModel):
    experiment: str
    variant: str
    duration_s: float
    energy_kwh: float
    co2_kg: float
    quality_score: Optional[float] = None
    notes: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    @validator('variant', 'timestamp')
    def must_have_variant_and_timestamp(cls, v):
        if v is None or (isinstance(v, str) and not v.strip()):
            raise ValueError('Every benchmark row must have a variant name and timestamp')
        return v
