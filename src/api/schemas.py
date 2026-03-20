"""Pydantic 请求/响应模型"""
from __future__ import annotations

from pydantic import BaseModel, field_validator


class ChatRequest(BaseModel):
    user_id: str = "default_user"
    query: str

    @field_validator("query")
    @classmethod
    def query_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("query 不能为空")
        return v.strip()


class ChatResponse(BaseModel):
    status: str
    answer: str
    timestamp: str


class StatusResponse(BaseModel):
    status: str
    mode: str
    timestamp: str


class SetModeRequest(BaseModel):
    mode: str


class SetModeResponse(BaseModel):
    success: bool
    message: str
    previous_mode: str | None = None
    current_mode: str | None = None
