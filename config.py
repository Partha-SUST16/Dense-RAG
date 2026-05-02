from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:4b"
    ollama_judge_model: str = "qwen3.5:4b"

    embed_model: str = "all-MiniLM-L6-v2"
    embed_dim: int = 384

    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_db: str = "rag"
    pg_user: str = "rag"
    pg_password: str = "rag"

    seed: int = 42
    request_timeout: float = 120.0

    @property
    def dsn(self) -> str:
        return (
            f"host={self.pg_host} port={self.pg_port} dbname={self.pg_db} "
            f"user={self.pg_user} password={self.pg_password}"
        )


settings = Settings()
