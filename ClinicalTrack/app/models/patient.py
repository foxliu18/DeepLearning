from sqlalchemy import Column, Integer, String, DateTime
from app.database import Base, engine
from app.schemas.PatientSchemas import PatientBase

class DBPatient(Base):
    __tablename__ = "patient"
    pb_id = Column(Integer, primary_key=True, index=True)
    pb_name = Column(String)
    pb_code = Column(String, unique=True,index=True)
    pb_phone = Column(String)
    pb_source = Column(String)
    pb_reg_date = Column(DateTime)

    def __init__(self, patientBase):
        self.pb_name = patientBase.pb_name
        self.pb_phone = patientBase.pb_phone
        self.pb_reg_date = patientBase.pb_reg_date
        self.pb_code = patientBase.pb_code
        self.pb_source = patientBase.pb_source

# 自动创建表结构（如果表不存在）
Base.metadata.create_all(bind=engine)