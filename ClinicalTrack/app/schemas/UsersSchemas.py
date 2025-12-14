from datetime import datetime

from pydantic import BaseModel
# =======================
# 3. Pydantic 模型 (Schemas)
# =======================
# 用于 API 接口的输入输出校验
class UserBase(BaseModel):
    code : str
    password : str
    name : str
    email: str | None = None
    roll : str | None = None
    property : str | None = None
    last_login : datetime | None = None


# 基础模型
class ItemBase(BaseModel):
    name: str
    description: str | None = None
    price: float

# 创建时使用的模型 (和 Base 一样，但未来可以扩展)
class ItemCreate(ItemBase):
    pass

# 读取时返回的模型 (包含 id)
class ItemResponse(ItemBase):
    id: int

    class Config:
        # Pydantic v2 写法: from_attributes = True
        # Pydantic v1 写法: orm_mode = True
        # 作用：让 Pydantic 能读取 SQLAlchemy 对象
        from_attributes = True
