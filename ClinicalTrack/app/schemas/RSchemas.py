from typing import Any, Generic, Optional, TypeVar, Union
from pydantic import BaseModel
from enum import Enum
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder

# 定义泛型，用于支持 IDE 数据类型补全
T = TypeVar("T")

class ResultCode(Enum):
    """业务状态码枚举"""
    SUCCESS = (200, "操作成功")
    ERROR = (500, "服务器内部错误")
    BAD_REQUEST = (400, "请求参数错误")
    UNAUTHORIZED = (401, "未授权或登录过期")
    FORBIDDEN = (403, "权限不足")
    NOT_FOUND = (404, "资源不存在")
    VALIDATION_ERROR = (422, "参数校验失败")

    def __init__(self, code: int, message: str):
        self.code = code
        self.message = message

# --- 核心返回模型 ---
class ResponseModel(BaseModel, Generic[T]):
    code: int
    message: str
    data: Optional[T] = None

class Result:
    """封装返回操作的工具类"""

    @staticmethod
    def ok(data: Any = None, message: str = ResultCode.SUCCESS.message) -> JSONResponse:
        """成功返回"""
        res = ResponseModel(
            code=ResultCode.SUCCESS.code,
            message=message,
            data=data
        )
        return JSONResponse(
            status_code=200,
            content=jsonable_encoder(res)
        )

    @staticmethod
    def fail(
        code: Union[ResultCode, int] = ResultCode.ERROR,
        message: str = None,
        data: Any = None,
        status_code: int = 200  # HTTP 状态码通常保持 200，由内部 code 区分业务错误
    ) -> JSONResponse:
        """失败返回"""
        if isinstance(code, ResultCode):
            actual_code = code.code
            actual_message = message or code.message
        else:
            actual_code = code
            actual_message = message or "Unknown Error"

        res = ResponseModel(
            code=actual_code,
            message=actual_message,
            data=data
        )
        return JSONResponse(
            status_code=status_code,
            content=jsonable_encoder(res)
        )