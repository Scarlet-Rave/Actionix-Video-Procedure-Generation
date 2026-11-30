"""Read-only timing export, including retries/failures. Never starts the app."""
import argparse
import csv
import json
from pathlib import Path
import sys
from .services.processing_timing import read_attempts

STAGES = ('recognition', 'bilingual_generation', 'document_export')


def summarize(records):
    result = []
    identities = {r['attempt_id'] for r in records}
    for record in records:
        if record.get('parent_attempt_id') in identities:
            continue
        row = dict(record)
        children = [r for r in records if r['root_attempt_id'] == record['root_attempt_id']]
        for stage in STAGES:
            values = [r['elapsed_seconds'] for r in children if r['operation'] == stage]
            row[stage+'_seconds'] = sum(values) if values and all(v is not None for v in values) else None
        result.append(row)
    return result


def select(records, videos, filenames=None, video_ids=None):
    names = {str(video['id']): video['original_filename'] for video in videos}
    selected = []
    for record in records:
        name = names.get(record.get('video_id'))
        if filenames is not None and name not in filenames:
            continue
        if video_ids and record.get('video_id') not in video_ids:
            continue
        selected.append(dict(record, video_filename=name))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, help='Evaluation JSON manifest; matches all uploads with its filenames')
    parser.add_argument('--video-id', action='append', default=[], help='Optional explicit video ID, repeatable')
    parser.add_argument('--log-dir', type=Path, help='Override timing journal directory')
    parser.add_argument('--output', type=Path, help='New .csv or .json output; existing files are never replaced')
    parser.add_argument('--details', action='store_true', help='Include every nested stage instead of one row per top-level attempt')
    args = parser.parse_args()
    filenames = None
    if args.manifest:
        value = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
        filenames = {r['filename'] for r in value['videos']}
    # No app/lifespan imports and no video reads. Query identities only.
    from sqlalchemy import select as sql_select
    from .database import get_engine
    from .models import Video
    with get_engine().connect() as connection:
        videos = [dict(row) for row in connection.execute(sql_select(Video.id, Video.original_filename)).mappings()]
    records = select(read_attempts(args.log_dir), videos, filenames, set(args.video_id))
    rows = records if args.details else summarize(records)
    if filenames is not None:
        recorded_names = {r['video_filename'] for r in records}
        print(json.dumps(dict(manifest_videos=len(filenames),videos_with_timing_records=len(recorded_names),
                              filenames_without_timing_records=sorted(filenames-recorded_names))), file=sys.stderr)
    if not args.output:
        print(json.dumps(rows, indent=2))
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == '.csv':
        columns = ['video_filename','video_id','attempt_id','root_attempt_id','parent_attempt_id',
                   'job_id','request_id','operation','status','started_at','finished_at','elapsed_seconds',
                   *[stage+'_seconds' for stage in STAGES],'clock','error_type','error_status']
        with args.output.open('x', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, columns, extrasaction='ignore')
            writer.writeheader(); writer.writerows(rows)
    else:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(rows, stream, indent=2)
    print(f'Exported {len(rows)} timing records to {args.output}')


if __name__ == '__main__':
    main()
