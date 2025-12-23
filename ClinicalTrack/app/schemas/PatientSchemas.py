import datetime

from pydantic import BaseModel

class PatientBase(BaseModel):
    pb_id : int | None = None
    pb_name : str
    pb_code: str | None = None
    pb_phone : str | None = None
    pb_source: str | None = None
    pb_reg_date: str | None = None