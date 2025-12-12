import secrets
import os
from typing import Annotated, Any, Literal

from pydantic import (
    AnyUrl,
    BeforeValidator,
    HttpUrl,
    computed_field,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


def parse_cors(v: Any) -> list[str] | str:
    if isinstance(v, str) and not v.startswith("["):
        return [i.strip() for i in v.split(",") if i.strip()]
    elif isinstance(v, list | str):
        return v
    raise ValueError(v)


class Settings(BaseSettings):
    if os.getenv("APP_ENV") == "development" or not os.getenv("APP_ENV"):
        model_config = SettingsConfigDict(
            env_file=".env.dev",
            env_ignore_empty=True,
            extra="ignore"
        )
    elif os.getenv("APP_ENV") == "production":
        model_config = SettingsConfigDict(
            env_file=".env.prod",
            env_ignore_empty=True,
            extra="ignore"
        )
    else:
        model_config = SettingsConfigDict(
            env_file=".env.dev",
            env_ignore_empty=True,
            extra="ignore"
        )


    SENTRY_DSN: HttpUrl | None = None
    PROJECT_NAME: str = "ClinicalTrack"
    API_V1_STR: str = "/api/v1"
    SECRET_KEY: str = secrets.token_urlsafe(32)
    # 60 minutes * 24 hours * 8 days = 8 days
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 8
    FRONTEND_HOST: str = "http://localhost:5173"
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def all_cors_origins(self) -> list[str]:
        return [str(origin).rstrip("/") for origin in self.BACKEND_CORS_ORIGINS] + [
            self.FRONTEND_HOST
        ]

    BACKEND_CORS_ORIGINS: Annotated[
        list[AnyUrl] | str, BeforeValidator(parse_cors)
    ] = []



settings = Settings()  # type: ignore