from fastapi import APIRouter, Depends, HTTPException
from datetime import datetime
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.user import DBItem, DBUser
from app.schemas.UsersSchemas import ItemResponse, ItemCreate, UserBase

userRouter = APIRouter(tags=['用户相关'])


@userRouter.post("/register", response_model=bool, summary="用户注册")
async def create_user(user:UserBase , db: Session = Depends(get_db) ):
    """
    创建用户
    """
    try:
        print(f"{user.username} + {user.roll} + {user.email}")
        db_user = DBUser(username=user.username,
                         roll=user.roll,
                         email=user.email,
                         status=user.status,
                         last_login=datetime.now())
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
        return True
    except Exception as err:
        print(err)
        return False

@userRouter.get("/users")
def get_user_by_id(username: str | None, pageNum: int, pageSize: int,db: Session = Depends(get_db)):
    if username == "":
        user_list = db.query(DBUser)
        total = user_list.count()
        # 4. 执行分页 (Offset 和 Limit)
        # page=1 -> skip 0; page=2 -> skip 10
        skip = (pageNum - 1) * pageSize
        users = user_list.offset(skip).limit(pageSize).all()

        return {
            "total": total,
            "items": users,
            "pageNum": pageNum,
            "pageSize": pageSize
        }
    else:
        # .first() 返回第一条匹配的数据，如果没有则返回 None
        user = db.query(DBUser).filter(DBUser.username == username).first()


        if user is None:
            raise HTTPException(status_code=404, detail="User not found")
        return user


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