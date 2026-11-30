from functools import lru_cache
from pathlib import Path
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_ROOT / '.env', env_file_encoding='utf-8', extra='ignore')
    development_pipeline_mode: str = Field(default='qwen_only', validation_alias='FYP_DEVELOPMENT_PIPELINE')
    gemini_model: str = 'gemini-3.8-flash'
    assistant_model: str = 'deepseek-r1:14b'
    assistant_timeout_seconds: int = Field(default=300, ge=15, le=600)
    assistant_library_timeout_seconds: int = Field(default=600, ge=15, le=600)
    assistant_max_output_tokens: int = Field(default=768, ge=256, le=2048)
    assistant_keep_alive_seconds: int = Field(default=120, ge=0, le=600)
    pipeline_worker_enabled: bool = Field(default=True, validation_alias='ACTIONIX_PIPELINE_WORKER_ENABLED')
    source_project_root: str = ''  # Optional old root when Project was renamed during transfer.
    db_host: str = 'localhost'
    db_port: int = Field(default=3306, ge=1, le=65535)
    db_name: str = 'fyp_procedure_db'
    db_user: str = ''
    db_password: SecretStr = SecretStr('')
    cors_origins: list[str] = ['http://localhost:5173', 'http://127.0.0.1:5173']
    max_upload_bytes: int = Field(default=512 * 1024 * 1024, gt=0)

    @field_validator('cors_origins')
    @classmethod
    def explicit_origins(cls, origins):
        if any(o == '*' or not o.startswith(('http://', 'https://')) for o in origins):
            raise ValueError('CORS origins must be explicit HTTP(S) origins')
        return origins

    @property
    def database_configured(self):
        return bool(self.db_user.strip() and self.db_name.strip() and self.db_host.strip())

    @property
    def upload_directory(self):
        return BACKEND_ROOT / 'storage/uploads'

    @property
    def output_directory(self):
        return BACKEND_ROOT / 'storage/outputs'


@lru_cache
def get_settings():
    return Settings()
