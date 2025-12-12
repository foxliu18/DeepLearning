from ctypes.wintypes import BOOL

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.user import DBItem
from app.schemas.UsersSchemas import ItemResponse, ItemCreate

userRouter = APIRouter(tags=['用户相关'])


@userRouter.post("/register/", summary="用户注册")
async def create_user(name:str = None , email:str = None , password:str = None ):
    """
    创建用户
    """

    return "True"

@userRouter.post("/items/", response_model=ItemResponse)
async def create_item(item: ItemCreate, db: Session = Depends(get_db)):
    # 1. 创建 ORM 对象
    db_item = DBItem(name=item.name, description=item.description, price=item.price)
    # 2. 添加到会话
    db.add(db_item)
    # 3. 提交事务 (保存到数据库)
    db.commit()
    # 4. 刷新对象 (获取数据库生成的 id)
    db.refresh(db_item)
    return db_item