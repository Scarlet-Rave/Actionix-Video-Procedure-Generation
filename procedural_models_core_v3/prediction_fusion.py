"""Deterministic fine-head product of experts over official valid action pairs.

No coarse-to-fine guesses, custom action ontology or language model involved.
"""
import numpy as np
from annotation_parser import FINE_COUNTS


def log_softmax(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Finite [N,classes] logits required')
    shifted = values - values.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def fuse_logits(logits, taxonomy, weights=(1., 1., 1.)):
    if taxonomy['granularity'] != 'fine' or taxonomy['counts'] != FINE_COUNTS:
        raise ValueError('Full official fine taxonomy required; coarse IDs cannot substitute')
    if set(taxonomy['actions']) != set(range(1380)) or any(w < 0 or not np.isfinite(w) for w in weights) or not any(weights):
        raise ValueError('Incomplete taxonomy or invalid fusion weights')
    lp = {k: log_softmax(logits[k]) for k in ('action', 'verb', 'noun')}
    count = len(lp['action'])
    if any(lp[k].shape != (count, FINE_COUNTS[k]) for k in lp):
        raise ValueError('Fine-head dimensions/row ownership mismatch')
    verbs = np.array([taxonomy['actions'][i]['verb_id'] for i in range(1380)])
    nouns = np.array([taxonomy['actions'][i]['noun_id'] for i in range(1380)])
    if ((verbs < 0) | (verbs >= 24)).any() or ((nouns < 0) | (nouns >= 90)).any():
        raise ValueError('Invalid official action-to-verb/noun map')
    scores = weights[0]*lp['action'] + weights[1]*lp['verb'][:, verbs] + weights[2]*lp['noun'][:, nouns]
    joint = np.exp(log_softmax(scores))
    result = []
    for i in range(count):
        a = int(scores[i].argmax())  # stable tie: lowest official ID
        label = taxonomy['actions'][a]
        raw = {k: int(lp[k][i].argmax()) for k in lp}
        ranking = np.sort(joint[i])
        result.append(dict(action_id=a, verb_id=label['verb_id'], noun_id=label['noun_id'],
            action=label['action'], verb=label['verb'], noun=label['noun'],
            confidence=float(joint[i, a]), confidence_kind='uncalibrated normalized joint probability',
            probability_margin=float(ranking[-1]-ranking[-2]), raw_head_argmax=raw,
            head_disagreement=raw['action'] != a or raw['verb'] != label['verb_id'] or raw['noun'] != label['noun_id']))
    return result
