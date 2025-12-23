from fastapi import APIRouter

from app.api.v1.UserApi import userRouter
from app.api.v1.PatientApi import patientRouter
from app.core.config import settings

api_router = APIRouter()
api_router.include_router(userRouter)
api_router.include_router(patientRouter)



if settings.ENVIRONMENT == "development":
    api_router.include_router(userRouter)