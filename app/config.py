"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    app_name: str = "Customer Support Agent"
    gemini_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    embedding_model: str = "models/gemini-embedding-001"
    vector_store_path: str = "./data/faiss_index"
    knowledge_base_path: str = "./data/sample_kb.txt"
    chunk_size: int = 500
    chunk_overlap: int = 50
    mlflow_tracking_uri: str = "http://localhost:5001"
    mlflow_experiment_name: str = "customer-support-agent"
    log_level: str = "INFO"
    demo_mode: bool = False

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
