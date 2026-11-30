"""Explicit local CLI; never runs at application startup."""
import argparse
from pathlib import Path
from uuid import UUID
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from pydantic import ValidationError
from .config import get_settings
from .database import get_engine
from .services.procedure_service import import_procedure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video-id', type=UUID, required=True)
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    if not get_settings().database_configured:
        print('SKIPPED: Configure MySQL before importing. No records changed.')
        return 2
    try:
        with Session(get_engine()) as session, session.begin():
            result = import_procedure(session, str(args.video_id), args.json)
            identity = result.id
        print('Imported procedure:', identity)
        return 0
    except (OSError, ValueError, ValidationError):
        print('Import rejected: source JSON invalid, video missing, or duplicate source. No records committed.')
        return 1
    except SQLAlchemyError:
        print('Import failed: database unavailable or schema not initialized. No records committed.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
