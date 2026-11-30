"""Install the generated-draft idempotency table and nullable step metadata."""
from sqlalchemy import inspect, text
from .models import GeneratedDraftSave
from .migrate_review import main


def migrate(engine):
    changes = []
    with engine.connect() as connection:
        if connection.scalar(text("SELECT GET_LOCK('fyp_generated_drafts_v1', 10)")) != 1:
            raise RuntimeError('Generated draft migration is already running')
        try:
            schema = inspect(connection)
            columns = {col['name']: col for col in schema.get_columns('procedure_steps')}
            if not columns['confidence_level']['nullable']:
                connection.execute(text(
                    "ALTER TABLE procedure_steps MODIFY COLUMN confidence_level ENUM('high','medium','low') NULL"))
                changes.append('procedure_steps.confidence_level nullable')
            if 'precaution' not in columns:
                connection.execute(text('ALTER TABLE procedure_steps ADD COLUMN precaution TEXT NULL'))
                changes.append('procedure_steps.precaution')
            if not schema.has_table(GeneratedDraftSave.__tablename__):
                GeneratedDraftSave.__table__.create(connection)
                changes.append(GeneratedDraftSave.__tablename__)
            connection.commit()
        finally:
            connection.execute(text("SELECT RELEASE_LOCK('fyp_generated_drafts_v1')"))
            connection.commit()
    return changes


if __name__ == '__main__':
    raise SystemExit(main(migrate, __doc__))
