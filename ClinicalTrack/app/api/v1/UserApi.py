from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session

from app.models.user import UserBase
from app.database import get_db

userRouter = APIRouter(tags=['用户相关'])


@userRouter.post("/register/", response_model=UserBase, summary="用户注册")
def create_user(user: UserBase.UserCreate, db: Session = Depends(get_db)):
	"""
	创建用户
	"""
	db_user = user_curd.get_user_by_email(db, email=user.email)
	if db_user:
		raise HTTPException(status_code=400, detail="Email already registered")
	return user_curd.create_user(db=db, user=user)