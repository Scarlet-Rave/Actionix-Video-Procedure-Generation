from .common import QWEN, PipelineError, research, save


def select_target(discovery):
    candidates = discovery['candidate_targets']
    if not candidates:
        candidates = [o['name'] for o in discovery['candidate_objects']
                      if o['category'] in ('target_object', 'handled_object') and o['hand_interaction_likely']]
    if not candidates:
        raise PipelineError('No visibly supported interaction target was discovered.')
    return candidates[0]


def run(ctx):
    module = research('discover_video_objects')
    folder = ctx.folder('discovery')
    metadata, sheet = module.extract(ctx.video, 12, folder)
    discovery = ctx.client.interpret(QWEN, module.PROMPT, module.SCHEMA, module.validate,
                                     folder/'inference', images=[sheet])
    # Select only from machine output, never a fixed task/object vocabulary.
    ctx.data.update(discovery=discovery, metadata=metadata, target=select_target(discovery))
    path = save(folder/'object_discovery.json', discovery)
    return [('discovery_json', path), ('visual_evidence', sheet)]
