from datetime import datetime
from pydantic import BaseModel, ConfigDict

class PatientBase(BaseModel):
    pb_id : int | None = None
    pb_name : str
    pb_code: str | None = None
    pb_phone : str | None = None
    pb_source: str | None = None
    pb_reg_date: datetime | None = None

    # 关键配置：允许从 SQLAlchemy 对象中提取数据
    model_config = ConfigDict(from_attributes=True)