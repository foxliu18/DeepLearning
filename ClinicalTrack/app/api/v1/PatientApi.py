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


@patientRouter.get('/getPatientList')
async def getPatients(db: Session = Depends(get_db)):
    """
    获取患者列表
    """
    try:
        patients = db.query(DBPatient).all()
        # 方式一：使用列表推导式（最清晰，推荐）
        # .model_validate() 会把 DBPatient 实例转为 PatientRead 实例
        result_list = [PatientBase.model_validate(p) for p in patients]
        return Result.ok(data=result_list)
    except Exception as err:
        print(err)
        return Result.fail(message=f"获取患者列表错误{err}")


@patientRouter.post('/editPatient')
async def editPatient(id: str, db: Session = Depends(get_db)):
    """
    依据ID编辑患者
    """
    try:
        patient_res = db.query(DBPatient).filter(id=id).first()
        patient = PatientBase.model_validate(patient_res)
        if patient is None:
            return Result.ok(data=patient)
        else:
            return Result.fail(message=" ")
    except Exception as err:
        print(err)
        return Result.fail(message=err)