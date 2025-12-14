from fastapi import APIRouter

from app.api.v1.UserApi import userRouter
from app.core.config import settings

api_router = APIRouter()
api_router.include_router(userRouter)



if settings.ENVIRONMENT == "development":
    api_router.include_router(userRouter)