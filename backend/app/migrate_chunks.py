"""Add only processing_units. Existing data/tables are never rewritten.
Run: python -m app.migrate_chunks [--admin for hidden local root entry].
"""
from sqlalchemy import inspect,text
from .models import ProcessingUnit

def migrate(engine):
    with engine.connect() as connection:
        mysql=engine.dialect.name=='mysql'
        if mysql and connection.scalar(text("SELECT GET_LOCK('fyp_processing_units_v1',10)"))!=1:
            raise RuntimeError('Chunk migration is already running')
        try:
            exists=inspect(connection).has_table('processing_units')
            if exists:
                columns={c['name'] for c in inspect(connection).get_columns('processing_units')}
                if not set(ProcessingUnit.__table__.columns.keys())<=columns:raise RuntimeError('Existing processing_units schema is incompatible; no automatic alteration')
            else:ProcessingUnit.__table__.create(connection,checkfirst=True)
            connection.commit();return not exists
        finally:
            if mysql:
                connection.execute(text("SELECT RELEASE_LOCK('fyp_processing_units_v1')"));connection.commit()

def main():
    from .database import get_engine
    import argparse,getpass,warnings
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL
    from .config import get_settings
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admin',action='store_true');args=parser.parse_args()
    engine=None
    try:
        if args.admin:
            c=get_settings()
            with warnings.catch_warnings():
                warnings.simplefilter('error',getpass.GetPassWarning);password=getpass.getpass('MySQL root password (hidden, not stored): ')
            engine=create_engine(URL.create('mysql+pymysql',username='root',password=password,host=c.db_host,port=c.db_port,database=c.db_name),hide_parameters=True)
            del password
        else:engine=get_engine()
        print({'processing_units_created':migrate(engine),'existing_rows_modified':False});return 0
    except Exception:
        print('Additive chunk migration did not complete. Run locally with --admin if CREATE permission is unavailable; no existing rows were changed.');return 1
    finally:
        if engine is not None:engine.dispose()
if __name__=='__main__':raise SystemExit(main())
