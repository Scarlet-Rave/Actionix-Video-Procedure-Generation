import json
from .common import QWEN, research, save, read


def run(ctx):
    helpers = research('interpret_generic_motion_segments')
    folder = ctx.folder('semantic_interpretation')
    results = []
    for region in ctx.data['motion']['regions']:
        for segment in region['consolidated_segments']:
            sid = segment['segment_id']
            destination = folder / sid.lower().replace('-', '_')
            schema=helpers.schema(helpers.SEGMENT_FIELDS)
            schema['properties']['segment_id']['const']=sid
            interpretation = ctx.client.interpret(QWEN,
                helpers.VISUAL_PROMPT + '\nRequired segment_id: ' + sid,
                schema,
                lambda data: helpers.validate(data, helpers.SEGMENT_FIELDS, sid),
                destination, [segment['visual_evidence']['contact_sheet_path']], tokens=4096)
            results.append(dict(segment_id=sid, start_time_seconds=segment['start_time_seconds'],
                end_time_seconds=segment['end_time_seconds'], interpretation=interpretation,
                metadata=read(destination/'inference_metadata.json')))
    fields = dict(sequence_relationship='string', meaningful_action_change='boolean',
        reason='string', overall_uncertainty='string')
    prompt = ('Compare ONLY the following chronological parsed visual interpretations. '
        'Describe their temporal relationship and any meaningful changes. Do not invent '
        'actions, confirm uncertain identities, use numeric confidence as reliability, or '
        'generate instructions. These are model hypotheses. Return JSON only.\n' +
        json.dumps([{k:v for k,v in row['interpretation'].items() if k != 'action_confidence'} for row in results]))
    sequence = ctx.client.interpret(QWEN, prompt, helpers.schema(fields),
        lambda data: helpers.validate(data, fields), folder/'sequence', tokens=4096)
    result = dict(segments=results, sequence_relationship=sequence)
    ctx.data['semantic'] = result
    return [('semantic_interpretation_json', save(folder/'semantic_interpretation.json', result))]
