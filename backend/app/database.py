from functools import lru_cache
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Session
from .config import get_settings


class Base(DeclarativeBase):
    pass


@lru_cache
def get_engine():
    settings = get_settings()
    if not settings.database_configured:
        raise RuntimeError('MySQL configuration is missing')
    url = URL.create('mysql+pymysql', username=settings.db_user,
                     password=settings.db_password.get_secret_value(), host=settings.db_host,
                     port=settings.db_port, database=settings.db_name, query={'charset': 'utf8mb4'})
    engine = create_engine(url, pool_pre_ping=True, pool_recycle=1800,
                           connect_args={'connect_timeout': 3, 'read_timeout': 10, 'write_timeout': 10})

    @event.listens_for(engine, 'connect')
    def utc_session(connection, _):
        with connection.cursor() as cursor:
            cursor.execute("SET time_zone = '+00:00'")
    return engine


def get_session():
    if not get_settings().database_configured:
        raise HTTPException(503, 'Database is not configured')
    with Session(get_engine(), expire_on_commit=False) as session:
        yield session
