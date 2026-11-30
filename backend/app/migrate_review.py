"""Additive local migration. Run with python -m app.migrate_review.

MySQL DDL commits implicitly: each column is independently resumable. No table
or application row is dropped; GET_LOCK serializes concurrent migration runs.
"""
from sqlalchemy import inspect, text
from .database import get_engine


def migrate(engine):
    changes=[]
    with engine.connect() as connection:
        acquired=connection.scalar(text("SELECT GET_LOCK('fyp_review_schema_v1', 10)"))
        if acquired != 1:
            raise RuntimeError('Review schema migration is already running')
        try:
            columns={c['name'] for c in inspect(connection).get_columns('procedures')}
            for name, definition in (
                ('review_status', "ENUM('draft','reviewed') NOT NULL DEFAULT 'draft'"),
                ('reviewed_at', 'DATETIME(6) NULL')):
                if name not in columns:
                    connection.execute(text(f'ALTER TABLE procedures ADD COLUMN {name} {definition}'))
                    connection.commit()
                    changes.append(name)
        finally:
            connection.execute(text("SELECT RELEASE_LOCK('fyp_review_schema_v1')"))
            connection.commit()
    return changes


def main(migration=migrate, description=__doc__):
    import argparse
    import getpass
    import warnings
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL
    from sqlalchemy.exc import SQLAlchemyError
    from .config import get_settings
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument('--admin',action='store_true',help='Prompt locally for root credentials; never store them')
    args=parser.parse_args()
    engine=None
    try:
        if args.admin:
            settings=get_settings()
            with warnings.catch_warnings():
                warnings.simplefilter('error',getpass.GetPassWarning)
                password=getpass.getpass('MySQL root password (hidden, not saved): ')
            url=URL.create('mysql+pymysql',username='root',password=password,
                host=settings.db_host,port=settings.db_port,database=settings.db_name,
                query={'charset':'utf8mb4'})
            engine=create_engine(url,hide_parameters=True,connect_args={'connect_timeout':5})
            del password, url
        else:
            engine=get_engine()
        print({('added_columns' if migration is migrate else 'changes'):migration(engine),'destructive_changes':False})
        return 0
    except (EOFError, getpass.GetPassWarning):
        print('Hidden password input unavailable. Run this command directly in local PowerShell; do not redirect input.')
        return 1
    except SQLAlchemyError:
        print('Migration not completed: database access or ALTER permission unavailable. Use --admin for a local hidden root-password prompt. No accounts or grants changed.')
        return 1
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == '__main__':
    raise SystemExit(main())
