from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from app.database import Base, engine


# 2. 数据库模型 (Models)
# =======================
# 对应数据库中的表结构
class DBItem(Base):
    __tablename__ = "items"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    description = Column(String, nullable=True)
    price = Column(Float)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String, unique=True, index=True)
    email = Column(String, unique=True)
    password = Column(String)
    name = Column(String, index=True)
    roll = Column(String, index=True)
    property = Column(String, index=True)
    last_login = Column(DateTime, index=True)

# 自动创建表结构（如果表不存在）
Base.metadata.create_all(bind=engine)