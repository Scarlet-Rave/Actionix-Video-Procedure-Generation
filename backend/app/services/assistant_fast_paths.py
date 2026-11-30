"""Small exact-intent lookups over recorded fields; no semantic aliases or model calls."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import re


@dataclass(frozen=True)
class FieldAnswer:
    text: str
    steps: tuple[int, ...]
    supported: bool = True


def normalized(value):
    return ' '.join(value.casefold().split())


def timestamp(value):
    tenths = int((Decimal(str(value)) * 10).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    return f'{tenths // 600:02d}:{tenths % 600 // 10:02d}.{tenths % 10}'


def field_answer(steps, question):
    """Return None for explanations, compound requests, or unrecognized wording."""
    q = normalized(question).rstrip('?.!')
    by_number = {row['step']: row for row in steps}
    field = None
    for noun, key in [('tool', 'tool'), ('target', 'target'), ('precaution', 'precaution')]:
        if re.fullmatch(rf'(?:list (?:all )?{noun}s?(?: (?:used|recorded|in (?:this |the )?(?:procedure|draft)))?|(?:what|which) {noun}s are (?:used|recorded)(?: in (?:this |the )?(?:procedure|draft))?)', q):
            field = key
            break
    if q == 'which steps have precautions': field = 'precaution'
    if field:
        groups = {}
        for row in steps:
            value = row.get(field)
            if not isinstance(value, str) or not value.strip(): continue
            key = normalized(value)
            groups.setdefault(key, [value.strip(), []])[1].append(row['step'])
        if not groups:
            return FieldAnswer(f'No {field}s are recorded in this draft.', (), False)
        lines = [f'{field.capitalize()}s recorded:']
        owned = []
        for text, numbers in groups.values():
            lines.append('• ' + text + ' — ' + ('Step ' if len(numbers) == 1 else 'Steps ') + ', '.join(map(str, numbers)))
            owned.extend(numbers)
        return FieldAnswer('\n'.join(lines), tuple(sorted(set(owned))))
    if re.fullmatch(r'how many steps (?:are there|are in (?:this |the )?(?:procedure|draft))', q):
        return FieldAnswer(f'This draft contains {len(steps)} steps.', tuple(by_number))
    match = re.fullmatch(r'(?:what (?:is the )?(timestamp|time|tool|target)(?: is used)? (?:for|in|of) step (\d+))', q)
    if match:
        field, number = match.group(1), int(match.group(2))
        row = by_number.get(number)
        if row is None: return FieldAnswer('That step is not recorded in this draft.', (), False)
        if field in ('timestamp', 'time'):
            text = timestamp(row['start']) + ' – ' + timestamp(row['end'])
        else:
            text = row.get(field)
            if not text: return FieldAnswer(f'No {field} is recorded for Step {number}.', (number,), False)
        return FieldAnswer(f'Step {number}: {text}', (number,))
    match = re.fullmatch(r'which steps (use|involve) (?:a |an |the )?([\w][\w /()-]{0,120})', q)
    if match:
        field = 'tool' if match.group(1) == 'use' else 'target'
        phrase = match.group(2)
        # A combined request is not an exact field lookup.
        if re.search(r'\b(?:and|or|explain|why|how|should)\b', phrase): return None
        pattern = r'(?<!\w)' + re.escape(phrase) + r'(?!\w)'
        matches = [row for row in steps if re.search(pattern, normalized(row.get(field) or ''))]
        if not matches: return FieldAnswer(f'No steps record that {field} in the {field} field.', (), False)
        return FieldAnswer('\n'.join(f"• Step {row['step']}: {row[field]}" for row in matches), tuple(row['step'] for row in matches))
    return None


def relevant_steps(steps, question, selected_step):
    """Explicit whole-procedure requests override step focus; never guess missing facts."""
    q = normalized(question)
    whole = (re.search(r'\b(?:which steps|all steps|all tools|all targets|all precautions|whole|entire)\b', q) or
             re.search(r'\b(?:summari[sz]e|summary|review)\b.*\b(?:procedure|draft|precautions)\b', q))
    if whole: return steps
    numbers = [int(value) for value in re.findall(r'\bstep\s+(\d+)\b', q)]
    multi = re.search(r'\bsteps\s+(\d+(?:\s*(?:,|and|&)\s*\d+)*)', q)
    if multi: numbers += [int(value) for value in re.findall(r'\d+', multi.group(1))]
    if numbers:
        if not set(numbers).issubset({row['step'] for row in steps}): return None
        return [row for row in steps if row['step'] in numbers]
    if selected_step is not None:
        return [row for row in steps if row['step'] == selected_step]
    # With no justified narrower scope, preserve all available evidence.
    return steps
