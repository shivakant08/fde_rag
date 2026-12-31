from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class RetrievalConfig(BaseModel):
    top_k: int = Field(default=3, ge=1, le=50)
    candidate_pool:int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    chunk_max_chars: int=Field(default=450, ge=100, le=8000)

    @model_validator(mode="after")
    def _check_pool(self)-> "RetrievalConfig":
        if self.candidate_pool < self.top_k:
            raise ValueError("candidate_pool must be >= top_k")
        return self


class RerankConfig(BaseModel):
    enabled:bool=False
    model: str= "qwen2.5:3b"
    min_score: float = Field(default=2.0, ge=0.0, le=10.0)
    temeperature: float= Field(default=0.0, ge=0.0, le=2.0)

class OllamaConfig(BaseModel):
    base_url: str= "http://127.0.0.1:11434"
    embed_model: str = "nomic_embed_text"
    chat_model : str = "qwen2.5:3b"
    connect_timeout_s: float=Field(default=5.0, gt=0)
    read_timeout_s: float= Field(default=60.0, gt=0)
    keep_alive: str= "10m"
    max_retries: int = Field(default=2, ge=0, le=5)

class Settings(BaseModel):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    db_path: str = "data/fde_rag.db"
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)

