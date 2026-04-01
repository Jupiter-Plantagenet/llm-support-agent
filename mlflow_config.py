"""MLflow experiment tracking configuration."""

import mlflow

from app.config import settings


def init_mlflow() -> None:
    """Initialize MLflow tracking for the support agent."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)


def log_query(query: str, answer: str, sources_count: int, latency_ms: float) -> None:
    """Log a single query interaction to MLflow."""
    with mlflow.start_run(nested=True):
        mlflow.log_params({
            "model": settings.openai_model,
            "embedding_model": settings.embedding_model,
        })
        mlflow.log_metrics({
            "sources_count": sources_count,
            "latency_ms": latency_ms,
        })
        mlflow.log_text(f"Q: {query}\nA: {answer}", "interaction.txt")
