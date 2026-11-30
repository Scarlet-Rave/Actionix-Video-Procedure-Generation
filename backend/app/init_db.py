"""Create missing tables only; database must already exist."""
from .config import get_settings
from .database import Base, get_engine
from . import models
from sqlalchemy.exc import SQLAlchemyError


def main():
    if not get_settings().database_configured:
        print('SKIPPED: MySQL credentials/configuration are missing. No tables were created.')
        return 2
    try:
        Base.metadata.create_all(get_engine(), checkfirst=True)
    except SQLAlchemyError:
        print('FAILED: MySQL unavailable or database/table permissions missing. No destructive migration performed.')
        return 1
    print('SUCCESS: Missing tables created; existing tables left unchanged.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
