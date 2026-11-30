"""Phase 4A language-only glossary/grammar. Never used by recognition or fusion."""
import re

TERMINOLOGY = {
    'screwdriver':'pemutar skru',
    'screw':'skru',
    'chassis':'casis',
    'wheel':'roda',
    'crane arm':'lengan kren',
    'bulldozer arm':'lengan jentolak',
    'hand':'tangan',
    'diagram':'rajah',
    'cabin':'kabin',
    'grill':'gril',
    'roller':'penggelek',
    # Literal Assembly101 part/state nouns, not recognition aliases.
    'partial toy':'mainan separa siap',
    'finished toy':'mainan siap',
    'front body':'badan hadapan',
    'rear body':'badan belakang',
    'roof':'bumbung',
    'connector':'penyambung',
    'step':'pemijak',
    'strap':'tali pengikat',
    # Literal targets used by the frozen eligible action taxonomy. Keep named
    # parts distinct; never substitute a generic component or infer a tool.
    'interior':'bahagian dalaman',
    'nut':'nat',
    'rear base':'tapak belakang',
    'front bumper':'bampar hadapan',
    'arm':'lengan',
    'dump bed':'bak muatan',
    'rear bumper':'bampar belakang',
    'arm connector':'penyambung lengan',
    'boom':'boom',
    'transport cabin':'kabin pengangkutan',
    'bucket':'baldi',
    'excavator arm':'lengan pengorek',
    'ladder basket':'bakul tangga',
    'track':'trek',
    'turntable top':'bahagian atas meja putar',
    'cylinder':'silinder',
    'rear roof':'bumbung belakang',
    'water tank':'tangki air',
    'water tank part':'bahagian tangki air',
    'engine cover':'penutup enjin',
    'container':'bekas',
    'lid':'penutup',
    'push frame':'rangka penolak',
    'mixer':'pengadun',
    'container part':'bahagian bekas',
    'ladder':'tangga',
    # Existing trusted generic terminology, retained for backward compatibility.
    'handheld tool':'alat tangan',
    'wheel assembly':'pemasangan roda',
    'target object':'objek sasaran',
    'object component':'komponen objek',
    'component':'komponen',
    'assembly':'pemasangan',
    'object':'objek',
}
ORDINALS={'first':'pertama','second':'kedua','third':'ketiga','fourth':'keempat'}
VERB_GUIDANCE={
    'unscrew':('Buka skru','Buka skru pada {target}'),
    'screw':('Ketatkan skru / Pasang skru','Ketatkan skru pada {target}'),
    'rotate':('Putarkan','Putarkan {target}'),
    'inspect':('Periksa','Periksa {target}'),
    'pick up':('Angkat','Angkat {target}'),
    'put down':('Letakkan','Letakkan {target}'),
    'remove':('Tanggalkan','Tanggalkan {target}'),
    'pull':('Tarik','Tarik {target}'),
    'tilt up':('Condongkan ... ke atas','Condongkan {target} ke atas'),
    'tilt down':('Condongkan ... ke bawah','Condongkan {target} ke bawah'),
    'position':('Letakkan / Posisikan','Letakkan {target}'),
    'clap':('Tepukkan, never tampar','Tepukkan {target}'),
    'attempt to remove':('Cuba tanggalkan','Cuba tanggalkan {target}'),
    'attempt to unscrew':('Cuba buka skru','Cuba buka skru pada {target}'),
    'position screw on':('Letakkan skru pada','Letakkan skru pada {target}'),
    'remove screw from':('Tanggalkan skru daripada','Tanggalkan skru daripada {target}'),
    'pass':('Hulurkan','Hulurkan {target}'),
    'push':('Tolak','Tolak {target}'),
    'spin':('Pusingkan','Pusingkan {target}'),
    'shake':('Goncangkan','Goncangkan {target}'),
    'attempt to position':('Cuba letakkan','Cuba letakkan {target}'),
    'attempt to pick up':('Cuba angkat','Cuba angkat {target}'),
    'attempt to put down':('Cuba letakkan','Cuba letakkan {target}'),
    'attempt to screw':('Cuba ketatkan skru','Cuba ketatkan skru pada {target}'),
}
_MALAY_PREFIXES={
    'unscrew':('buka skru',),'screw':('ketatkan skru','pasang skru'),
    'rotate':('putarkan',),'inspect':('periksa',),'pick up':('angkat',),
    'put down':('letakkan',),'remove':('tanggalkan',),'pull':('tarik',),
    'tilt up':('condongkan',),'tilt down':('condongkan',),
    'position':('letakkan','posisikan'),'clap':('tepukkan',),
    'attempt to remove':('cuba tanggalkan',),
    'attempt to unscrew':('cuba buka skru',),
    'position screw on':('letakkan skru pada',),'pass':('hulurkan',),
    'remove screw from':('tanggalkan skru daripada',),
    'push':('tolak',),'spin':('pusingkan',),'shake':('goncangkan',),
    'attempt to position':('cuba letakkan',),'attempt to pick up':('cuba angkat',),
    'attempt to put down':('cuba letakkan',),'attempt to screw':('cuba ketatkan skru',),
}
# Explicit, finite grammatical rewrites. These never rewrite detected_action.
ENGLISH_PREFIXES={'put down':('put down','place','put'),'position':('position','place')}
ENGLISH_PREFIXES['position screw on']=('position screw on','position the screw on','position a screw on',
                                      'place screw on','place the screw on','place a screw on')
ENGLISH_PREFIXES['remove screw from']=('remove screw from','remove the screw from','remove a screw from')


class LanguageValidationError(ValueError):
    """Only wording failed; source-fact/JSON failures must not use this class."""


def normalized(text):
    return ' '.join(text.casefold().split())


def _pattern(phrase):
    return r'(?<!\w)'+re.escape(phrase).replace(r'\ ',r'\s+')+r'(?!\w)'


def terms_in(text,glossary=TERMINOLOGY):
    """Longest non-overlapping whole phrases; e.g. screwdriver is not screw."""
    remaining=normalized(text)
    found=set()
    for term in sorted(glossary,key=lambda x:(-len(x),x)):
        pattern=_pattern(term)
        if re.search(pattern,remaining):
            found.add(term)
            remaining=re.sub(pattern,' ',remaining)
    return found


def translate_phrase(text):
    value=normalized(text)
    if value in TERMINOLOGY:
        return TERMINOLOGY[value]
    match=re.fullmatch(r'(first|second|third|fourth) (.+)',value)
    if match and match.group(2) in TERMINOLOGY:
        return TERMINOLOGY[match.group(2)]+' '+ORDINALS[match.group(1)]
    transfer=re.fullmatch(r'(.+) to other hand',value)
    if transfer:
        return translate_phrase(transfer.group(1))+' ke tangan yang satu lagi'
    raise ValueError('No supported exact terminology phrase: '+text)


def source_verb(row):
    return normalized(row['verb']['label'])


def _content_words(text,tool):
    grammar={'a','an','the','with','of'}
    if tool is not None:grammar.add('using')
    if tool is not None and normalized(tool)=='hand':grammar.add('your')
    return [w for w in re.findall(r'[a-z0-9]+',text.casefold()) if w not in grammar]


def _exact_compositional_label(row):
    """Templates require an exact verb + recorded target [+ explicit tool] label."""
    label=normalized(row['detected_action']['label'])
    expected=source_verb(row)+' '+normalized(row['target'])
    if row['tool'] is not None:expected+=' with '+normalized(row['tool'])
    if label!=expected:
        raise ValueError('Detected label has unsupported qualifiers or ambiguous grammar')


def english_template(row):
    _exact_compositional_label(row)
    verb=source_verb(row);target=row['target'];tool=row['tool']
    if verb=='clap' and normalized(target)=='hand' and tool is None:
        return 'Clap your hands.'
    if verb=='put down':body='Place the '+target+' down'
    elif verb=='position':body='Position the '+target
    elif verb=='position screw on':body='Position the screw on the '+target
    elif verb=='remove screw from':body='Remove the screw from the '+target
    elif verb=='pass' and target.endswith(' to other hand'):
        body='Pass the '+target[:-len(' to other hand')]+' to the other hand'
    else:body=verb[:1].upper()+verb[1:]+' the '+target
    if tool is not None:
        article='an' if tool[:1].casefold() in 'aeiou' else 'a'
        body+=' using '+article+' '+tool
    return body+'.'


def bilingual_template(row):
    _exact_compositional_label(row)
    verb=source_verb(row)
    if verb not in VERB_GUIDANCE:
        raise ValueError('No supported deterministic action wording')
    if verb=='clap' and (normalized(row['target'])!='hand' or row['tool'] is not None):
        raise ValueError('Clap template is supported only for the literal hand action')
    target_ms=translate_phrase(row['target'])
    body=VERB_GUIDANCE[verb][1].format(target=target_ms)
    if verb in ('screw','unscrew') and re.fullmatch(r'(?:(?:first|second|third|fourth) )?screw',normalized(row['target'])):
        body=('Buka ' if verb=='unscrew' else 'Ketatkan ')+target_ms
    if row['tool'] is not None:
        body+=' menggunakan '+translate_phrase(row['tool'])
    return english_template(row),body+'.'


def prompt_guidance(rows):
    source=' '.join(' '.join((r['detected_action']['label'],r['target'],r['tool'] or '')) for r in rows)
    terms=terms_in(source)
    ordinals={k:v for k,v in ORDINALS.items() if re.search(_pattern(k),normalized(source))}
    verbs=sorted({source_verb(r) for r in rows})
    return dict(terminology={k:TERMINOLOGY[k] for k in sorted(terms)},ordinals=ordinals,
                verbs={k:VERB_GUIDANCE[k][0] for k in verbs if k in VERB_GUIDANCE})


def validate_english(text,row):
    value=text.strip();verb=source_verb(row)
    prefixes=ENGLISH_PREFIXES.get(verb,(verb,))
    if (not value or not value[:1].isupper() or value[-1:] not in ('.','!')
            or not any(re.match(_pattern(p),value,re.I) for p in prefixes)):
        raise LanguageValidationError('English must begin with the supported imperative verb and end with punctuation')
    actual=_content_words(value,row['tool'])
    expected=_content_words(row['detected_action']['label'],row['tool'])
    allowed=[expected]
    if verb in ('position','position screw on') and actual[:1]==['place']:
        actual=['position']+actual[1:]
    if verb=='put down':
        try:
            _exact_compositional_label(row)
            target=_content_words(row['target'],row['tool'])
            tool=[] if row['tool'] is None else _content_words(row['tool'],row['tool'])
            allowed.extend([['place']+target+['down']+tool,['put']+target+['down']+tool])
        except ValueError:pass
    if verb=='clap' and normalized(row['detected_action']['label'])=='clap hand' and row['tool'] is None:
        allowed.append(['clap','your','hands'])
    if actual not in allowed:
        raise LanguageValidationError('English adds/removes/changes supported action, object or tool content')


def validate_malay(text,row):
    value=normalized(text).rstrip('.!')
    verb=source_verb(row)
    source=' '.join((row['detected_action']['label'],row['target'],row['tool'] or ''))
    if verb=='unscrew' and re.search(r'\blonggok\w*\b',value):
        raise LanguageValidationError('Invalid Malay longgok translation for unscrew')
    if verb=='clap' and re.search(r'\btampar\w*\b',value):
        raise LanguageValidationError('Invalid Malay tampar translation for clap')
    if re.search(_pattern('crane arm'),normalized(source)) and re.search(r'\bkran\b',value):
        raise LanguageValidationError('Crane arm must use Malaysian kren, not kran')
    prefixes=_MALAY_PREFIXES.get(verb)
    if prefixes and not any(re.match(_pattern(p),value) for p in prefixes):
        raise LanguageValidationError('Malay wording does not use supported source-verb guidance')
    expected_terms=terms_in(source)
    for term in expected_terms:
        if not re.search(_pattern(TERMINOLOGY[term]),value):
            raise LanguageValidationError('Malay terminology missing/incorrect for '+term)
    if row['tool'] is not None:
        try:tool_ms=translate_phrase(row['tool'])
        except ValueError:tool_ms=None
        if tool_ms and not re.search(_pattern(tool_ms),value):
            raise LanguageValidationError('Malay tool terminology contradicts recorded tool')
    # Detect other known objects/tools rather than treating their presence as
    # harmless prose. Longest matches avoid interpreting pemutar skru as skru.
    reverse={translation:term for term,translation in TERMINOLOGY.items()}
    allowed=set(expected_terms)
    if verb in ('unscrew','screw','attempt to unscrew','attempt to screw'):allowed.add('screw')
    actual={reverse[t] for t in terms_in(value,reverse)}
    if actual-allowed:
        raise LanguageValidationError('Malay introduces a different known object/tool')
    for ordinal,translation in ORDINALS.items():
        if re.search(_pattern(translation),value) and not re.search(_pattern(ordinal),normalized(source)):
            raise LanguageValidationError('Malay changes the recorded object ordinal')
        if re.search(_pattern(ordinal),normalized(source)) and not re.search(_pattern(translation),value):
            raise LanguageValidationError('Malay omits the recorded object ordinal')
    if verb in ('tilt up','tilt down'):
        required='ke atas' if verb=='tilt up' else 'ke bawah'
        forbidden='ke bawah' if verb=='tilt up' else 'ke atas'
        if not re.search(_pattern(required),value) or re.search(_pattern(forbidden),value):
            raise LanguageValidationError('Malay changes the recorded tilt direction')
    if prefixes:
        # A second known operation is not justified by a single detected label.
        permitted=set(prefixes)
        # Remove the one validated leading phrase before looking for another
        # operation. "Cuba tanggalkan" contains "tanggalkan", but is one
        # attempted action, not two different actions.
        remainder=value
        for prefix in sorted(prefixes,key=len,reverse=True):
            if re.match(_pattern(prefix),value):
                remainder=re.sub('^'+_pattern(prefix),'',value,count=1)
                break
        for options in _MALAY_PREFIXES.values():
            for other in options:
                if other not in permitted and re.search(_pattern(other),remainder):
                    raise LanguageValidationError('Malay introduces a different known action')

