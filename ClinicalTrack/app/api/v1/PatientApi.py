from datetime import datetime

from fastapi import Depends, APIRouter
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.patient import DBPatient
from app.schemas.PatientSchemas import PatientBase
from app.schemas.RSchemas import Result

patientRouter = APIRouter(tags=['患者相关'])

@patientRouter.post('/addPatient')
async def add_patient(patient: PatientBase, db: Session = Depends(get_db)):
    """
    添加患者
    """
    try:
        db_patient = DBPatient(patient)
        db_patient.pb_reg_date = datetime.now()
        db.add(db_patient)
        db.commit()
        db.refresh(db_patient)
        return Result.ok(message="保存成功", data=patient)
    except Exception as err:
        print(err)
        return Result.fail(message=err)
