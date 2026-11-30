"""Controlled bilingual wording; no model prose enters executable instructions."""
from .gemma_config import CANONICAL_ACTIONS

# Lexical forms only: these never select an action or infer an object identity.
TARGET_MS={'target object':'objek sasaran','object':'objek','component':'komponen',
    'assembly':'pemasangan','object component':'komponen objek','wheel assembly':'pemasangan roda'}
TEMPLATES={
    'ENGAGE':('Engage {tool} with {target}.','Sentuh {target_ms} dengan {tool_ms}.'),
    'MANIPULATE':('Manipulate {target} with {tool}.','Manipulasi {target_ms} dengan {tool_ms}.'),
    'WITHDRAW':('Withdraw {tool} from {target}.','Tarik {tool_ms} menjauhi {target_ms}.'),
    'REPOSITION':('Reposition {tool} at {target}.','Ubah kedudukan {tool_ms} pada {target_ms}.'),
    'TRANSITION':('Transition at {target} with {tool}.','Beralih pada {target_ms} dengan {tool_ms}.'),
    'UNDETERMINED':('The interaction at {target} with {tool} is unclear.','Interaksi {tool_ms} pada {target_ms} tidak jelas.')}
WITHOUT_TOOL={
    'ENGAGE':('Engage the {target}.','Sentuh {target_ms}.'),
    'MANIPULATE':('Manipulate the {target}.','Manipulasi {target_ms}.'),
    'WITHDRAW':('Withdraw from the {target}.','Tarik menjauhi {target_ms}.'),
    'REPOSITION':('Reposition at the {target}.','Ubah kedudukan pada {target_ms}.'),
    'TRANSITION':('Transition at the {target}.','Beralih pada {target_ms}.'),
    'UNDETERMINED':('The interaction at the {target} is unclear.','Interaksi pada {target_ms} tidak jelas.')}

def instructions(action,tool,target):
    if action not in CANONICAL_ACTIONS:raise ValueError('Invalid canonical action')
    if tool not in ('','handheld tool'):raise ValueError('Unresolved tool must remain generic')
    if not isinstance(target,str) or not target.strip():raise ValueError('Missing validated target')
    # Unknown terms/proper nouns are copied literally, never guessed/transliterated.
    words=dict(tool=tool,target=target,tool_ms='alat tangan',target_ms=TARGET_MS.get(target,target))
    pair=(TEMPLATES if tool else WITHOUT_TOOL)[action]
    return tuple(text.format(**words) for text in pair)
