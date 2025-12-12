from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy import create_engine, Column, Integer, String, Float

# =======================
# 1. 数据库配置 (Database)
# =======================
SQLALCHEMY_DATABASE_URL = "sqlite:///./clinical_app.db"

# connect_args={"check_same_thread": False} 是 SQLite 必须的
# 因为 FastAPI 是多线程的，而 SQLite 默认只允许单线程访问
engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
