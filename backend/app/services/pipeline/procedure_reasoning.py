"""Text-only reasoning from machine evidence, with deterministic source auditing."""
import copy
import json
import math
import re
from collections import Counter
from pydantic import ValidationError
from .common import DEEPSEEK, PipelineError, save, read, research
from ..procedure_service import InputProcedure

LEVELS = ['high', 'medium', 'low']
PROMPT = '''Generate a small chronological DRAFT procedure using ONLY the supplied
machine-generated evidence. Do not inject knowledge of the real task. Do not force
a step count. A withdrawal may be ending/supporting evidence rather than an
instruction. Every source segment must be assigned exactly once to either a step
or supporting transition; only adjacent segments may combine. Copy exact source
start/end times. Preserve unobserved gaps and uncertainty.
Candidate labels are hypotheses, not ground truth. When tool identity is unresolved,
use 'handheld tool' in executable wording and tool name, with identity_status
'unresolved'; competing labels belong only in uncertainty. Do not promote detector
ranking or numeric VLM confidence into confirmation. Describe only visually
supported generic operations. Never infer tightening/loosening from grip changes or
still images. Do not invent removal, installation, exact fasteners, materials,
torque, rotation counts, safety precautions or hidden intent. Unsupported specifics
must remain uncertain, not executable instructions. Qualitative confidence is an
evidence assessment, not a probability. Keep title neutral, summary explicitly a
draft, uncertainty explicit. Return complete JSON only with the requested schema.
Keep reasoning concise. No final SOP wording or extra text.'''
PROMPT += '''
Prioritize hand_action, tool_motion and visible_change over possible_action.
possible_action is a tentative semantic hypothesis, not a confirmed operation.
Do not promote inferred adjustment, repair, fastening, removal or installation
purpose unless the observable descriptions actually establish it. When purpose
is unknown use neutral positioning, engagement, manipulation or withdrawal words
only where those motions are supported. The summary must also remain neutral.
Do not invent an engagement that is already underway at the first frame.
Choose source ownership first: a source assigned to a step cannot also own a
supporting transition. Put general ambiguous observations in unresolved_observations
without assigning sources. This is an evidence-based draft, not a verified SOP.
If upstream identity is unresolved, uncertain, ambiguous, or has conflicting
semantic/localization candidates without a resolved identity, every procedure-facing
tool reference MUST use the canonical generic label 'handheld tool'. This includes
tools[].name, procedure_steps[].tool, instruction and action, and title/summary.
Candidate identities may appear only in uncertainty/evidence fields. Never promote
a candidate name into procedural wording unless upstream identity is resolved.
Keep tool identity_status 'unresolved' and retain competing candidates and all
rotation/action ambiguity in evidence or uncertainty for human review.
'''


def normalize_tool_identity(data, evidence):
    """Canonicalize only known aliases of the single unresolved upstream tool."""
    result=copy.deepcopy(data)
    state=evidence.get('tool_identity',{})
    status=state.get('status',state.get('resolution_status'))
    unresolved=state.get('unresolved') is True or status in ('unresolved','uncertain','ambiguous')
    if state.get('resolved') is True or status=='resolved': unresolved=False
    # A negative normal-pipeline flag is an explicit resolved state. Otherwise
    # conflicting candidates are sufficient evidence of ambiguity.
    if 'unresolved' not in state and 'resolved' not in state and status is None:
        a,b=state.get('semantic_candidate'),state.get('localization_candidate')
        unresolved=isinstance(a,str) and isinstance(b,str) and a.strip().casefold()!=b.strip().casefold()
    names=[state.get('semantic_candidate'),state.get('localization_candidate')]
    if isinstance(state.get('candidate_names'),list): names+=state['candidate_names']
    names=list(dict.fromkeys(n for n in names if isinstance(n,str) and n.strip() and n.strip().casefold()!='handheld tool'))
    audit=dict(repair_applied=False,operations=[],upstream_unresolved=bool(unresolved),
        upstream_candidates=names,identity_confirmed_by_repair=False)
    if not unresolved or not isinstance(result,dict) or not names: return result,audit
    # Leave malformed structures for the existing strict validator. In
    # particular, do not turn an invalid/confirmed status into an accepted enum.
    if check_schema(result,schema(list(evidence.get('segments',{})))): return result,audit
    aliases={n.strip().casefold() for n in names}
    pattern=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(n.strip()) for n in sorted(names,key=len,reverse=True))+r')(?!\w)',re.I)
    def replace(owner,key,path):
        original=owner[key]
        matches=pattern.findall(original)
        if not matches:return []
        value=pattern.sub('handheld tool',original)
        owner[key]=value
        audit['operations'].append(dict(operation='canonicalize_unresolved_tool',field=path,
            original=original,normalized=value,candidate_names=list(dict.fromkeys(matches))))
        return matches
    def retain(owner,labels,path):
        if not labels:return
        old=owner['uncertainty']
        missing=[n for n in dict.fromkeys(labels) if n.casefold() not in old.casefold()]
        if missing:
            owner['uncertainty']=old+' Tool identity unresolved; candidate labels: '+', '.join(missing)+'.'
            audit['operations'].append(dict(operation='retain_candidate_uncertainty',field=path,
                original=old,normalized=owner['uncertainty']))
    for i,tool in enumerate(result['tools']):
        if tool['name'].strip().casefold() in aliases:
            original=tool['name'];tool['name']='handheld tool';tool['identity_status']='unresolved'
            audit['operations'].append(dict(operation='canonicalize_unresolved_tool',field=f'tools[{i}].name',
                original=original,normalized='handheld tool',original_identity_status=data['tools'][i]['identity_status'],
                identity_status='unresolved'))
            retain(tool,[original],f'tools[{i}].uncertainty')
        elif tool['name'].strip().casefold()=='handheld tool' and tool['identity_status']=='candidate':
            tool['identity_status']='unresolved'
            audit['operations'].append(dict(operation='retain_unresolved_status',field=f'tools[{i}].identity_status',original='candidate',normalized='unresolved'))
    for i,step in enumerate(result['procedure_steps']):
        labels=[]
        for key in ('instruction','action','tool'):
            labels+=replace(step,key,f'procedure_steps[{i}].{key}')
        retain(step,labels,f'procedure_steps[{i}].uncertainty')
    for key in ('procedure_title','procedure_summary'):
        replace(result,key,key)
    audit['repair_applied']=bool(audit['operations'])
    return result,audit


def normalized(data,evidence):
    """Reuse the research accounting audit; never rewrite semantic strings."""
    legacy={'segments':[dict(segment_id=sid,start_time=s['start_time'],end_time=s['end_time'])
        for sid,s in evidence['segments'].items()]}
    result,audit=research('build_generic_procedure').normalize_duplicate_accounting(data,legacy)
    # Times are numerical source annotations, not a model-authored semantic
    # decision. Derive them only after source ownership is unambiguous.
    try:
        owned=[sid for section in ('procedure_steps','supporting_transitions') for item in result[section] for sid in item['source_segments']]
        if Counter(owned)==Counter(evidence['segments']):
            for section in ('procedure_steps','supporting_transitions'):
                for item in result[section]:
                    ids=item['source_segments']
                    for key,sid in (('start_time',ids[0]),('end_time',ids[-1])):
                        expected=evidence['segments'][sid][key]
                        if item.get(key)!=expected:
                            audit.append(dict(operation='derive_source_timing',source_segments=ids,field=key,
                                model_value=item.get(key),source_value=expected))
                            item[key]=expected
    except (KeyError,TypeError,IndexError): pass
    return result,audit


def schema(ids):
    text = {'type':'string', 'minLength':1}
    sources = {'type':'array','minItems':1,'uniqueItems':True,'items':{'type':'string','enum':ids}}
    def obj(properties):
        return dict(type='object', additionalProperties=False, required=list(properties), properties=properties)
    times = {'start_time':{'type':'number','minimum':0}, 'end_time':{'type':'number','minimum':0}, 'source_segments':sources}
    tool = obj({**{k:text for k in ('name','evidence','uncertainty')},
        'identity_status':{'type':'string','enum':['candidate','unresolved']}})
    step = obj({**{k:text for k in ('instruction','action','target','evidence_summary','uncertainty')},
        'tool':{'type':'string'}, 'step_number':{'type':'integer','minimum':1}, **times,
        'confidence_level':{'type':'string','enum':LEVELS}})
    transition = obj({**times,'observation':text,'uncertainty':text})
    return obj({**{k:text for k in ('procedure_title','procedure_summary','target_object')},
        'tools':{'type':'array','items':tool}, 'procedure_steps':{'type':'array','minItems':1,'items':step},
        'supporting_transitions':{'type':'array','items':transition},
        'unresolved_observations':{'type':'array','items':text}})


def validate(data, evidence):
    errors=[]
    try:
        InputProcedure.model_validate(data)
        definitions=schema(list(evidence['segments']))
        errors.extend(check_schema(data,definitions))
        if errors: return errors
        owned=[]
        order=list(evidence['segments'])
        for section in ('procedure_steps','supporting_transitions'):
            previous=-1
            for item in data[section]:
                ids=item['source_segments']; owned.extend(ids)
                indices=[order.index(i) for i in ids]
                if indices != list(range(indices[0],indices[0]+len(ids))) or indices[0]<=previous:
                    errors.append('Sources must be adjacent and chronological')
                previous=indices[-1]
                start=evidence['segments'][ids[0]]['start_time']; end=evidence['segments'][ids[-1]]['end_time']
                if abs(item['start_time']-start)>1e-6 or abs(item['end_time']-end)>1e-6:
                    errors.append('Copy exact source start/end timestamps')
        if Counter(owned)!=Counter(order): errors.append('Each source must occur exactly once')
        if evidence['tool_identity']['unresolved']:
            if any(t['name'].lower()!='handheld tool' or t['identity_status']!='unresolved' for t in data['tools']):
                errors.append('Unresolved tool must remain handheld tool, unresolved')
            if any(s['tool'].lower() not in ('','handheld tool') for s in data['procedure_steps']):
                errors.append('Do not confirm competing tool candidates')
            if any(s['tool'].strip() for s in data['procedure_steps']) and not data['tools']:
                errors.append('The procedurally used tool must be listed')
            candidates=[evidence['tool_identity'].get(k) for k in ('semantic_candidate','localization_candidate')]
            for step in data['procedure_steps']:
                wording=' '.join(step[k] for k in ('instruction','action'))
                if any(c and c.lower()!='handheld tool' and re.search(r'(?<!\w)'+re.escape(c)+r'(?!\w)',wording,re.I) for c in candidates):
                    errors.append('Competing candidate labels belong in uncertainty metadata, not instructions')
        # Conservative lexical guard on executable claims only. Narrative
        # uncertainty may explain unsupported alternatives. Evidence must itself
        # positively establish a specific operation, not merely name it in doubt.
        unsupported=re.compile(r'\b(tighten\w*|loosen\w*|fasten\w*|unscrew\w*|remov\w*|install\w*|adjust\w*|repair\w*|torque|clockwise|counterclockwise)\b',re.I)
        for step in data['procedure_steps']:
            observations=[evidence['segments'][sid]['visual'] for sid in step['source_segments']]
            supported=' '.join(' '.join(v.get(k,'') for k in ('hand_action','tool_motion','visible_change')) for v in observations
                if not re.search(r'uncertain|unknown|ambiguous|cannot|not established|undetermined',v.get('uncertainty',''),re.I))
            claims=' '.join(step[k] for k in ('instruction','action','target'))
            for term in unsupported.findall(claims):
                if not re.search(r'\b'+re.escape(term)+r'\b',supported,re.I):
                    errors.append('Unsupported executable claim: '+term)
        narrative=' '.join(data[k] for k in ('procedure_title','procedure_summary'))
        observed=' '.join(s['visual'].get(k,'') for s in evidence['segments'].values() for k in ('hand_action','tool_motion','visible_change'))
        if not re.search(r'not|cannot|uncertain|unestablished|unresolved|ambiguous',narrative,re.I):
            for term in unsupported.findall(narrative):
                if not re.search(r'\b'+re.escape(term)+r'\b',observed,re.I):
                    errors.append('Unsupported purpose in title/summary: '+term)
    except ValidationError as error:
        errors.extend('Invalid field '+'.'.join(map(str,e['loc']))+': '+e['msg'] for e in error.errors())
    except (KeyError, TypeError, ValueError) as error:
        errors.append('Invalid procedure structure: '+type(error).__name__)
    return errors


def check_schema(value, definition, path='response'):
    """Validate the deliberately small output-schema subset without a new dependency."""
    errors=[]
    kind=definition['type']
    valid={'object':isinstance(value,dict),'array':isinstance(value,list),
        'string':isinstance(value,str),'integer':type(value) is int,
        'number':type(value) in (int,float) and math.isfinite(value)}[kind]
    if not valid: return [path+': invalid type']
    if 'enum' in definition and value not in definition['enum']: errors.append(path+': invalid enum')
    if kind=='object':
        if set(value)!=set(definition['required']): errors.append(path+': missing or extra fields')
        for key,spec in definition['properties'].items():
            if key in value: errors.extend(check_schema(value[key],spec,path+'.'+key))
    if kind=='array':
        if len(value)<definition.get('minItems',0): errors.append(path+': too few items')
        for i,item in enumerate(value): errors.extend(check_schema(item,definition['items'],path+f'[{i}]'))
    if kind=='string' and len(value.strip())<definition.get('minLength',0): errors.append(path+': empty text')
    if kind in ('number','integer') and value<definition.get('minimum',0): errors.append(path+': invalid range')
    return errors


def run(ctx):
    folder=ctx.folder('procedure')
    inference_folder=folder
    if any(folder.glob('attempt_*_raw.txt')):
        number=1
        while (folder/f'inference_retry_{number}').exists(): number+=1
        inference_folder=folder/f'inference_retry_{number}'
        inference_folder.mkdir()
    # Also applies on durable resume, where the new client has no active-model
    # marker even if Ollama retained a model from an earlier process.
    ctx.release_detector()
    ctx.client.release()
    motion={s['segment_id']:s for r in ctx.data['motion']['regions'] for s in r['consolidated_segments']}
    evidence=dict(target_candidate=ctx.data['target'], tool_identity={
        'semantic_candidate':ctx.data['hoi']['semantic_tool_candidate'],
        'localization_candidate':ctx.data['hoi']['localization_tool_candidate'],
        'unresolved':ctx.data['hoi']['tool_identity_unresolved']}, segments={},
        sequence_relationship=ctx.data['semantic']['sequence_relationship'],
        limitations=['Sparse visual frames; spatial proximity is not proven contact.',
            'Motion displacement is not a semantic action label. Numeric VLM confidence is uncalibrated.'])
    for row in ctx.data['semantic']['segments']:
        s=motion[row['segment_id']]
        evidence['segments'][row['segment_id']]=dict(start_time=s['start_time_seconds'],end_time=s['end_time_seconds'],
            visual={k:v for k,v in row['interpretation'].items() if k!='action_confidence'},
            interaction_evidence=s['interaction_evidence'],
            motion={k:s.get(k) for k in ('mean_motion','maximum_motion','motion_standard_deviation','number_of_motion_peaks')})
    save(inference_folder/'evidence_packet.json',evidence)
    result=ctx.client.interpret(DEEPSEEK,PROMPT+'\nEvidence:\n'+json.dumps(evidence),
        schema(list(motion)),lambda d:validate(normalized(d,evidence)[0],evidence),inference_folder,tokens=8192,
        normalizer=lambda d:normalize_tool_identity(d,evidence))
    # Add only mechanically derived observed intervals; semantic strings are
    # copied unchanged. Overall spans never imply continuity across missing gaps.
    result,normalization_audit=normalized(result,evidence)
    for section in ('procedure_steps','supporting_transitions'):
        for item in result[section]:
            periods=[]
            for sid in item['source_segments']:
                s=motion[sid]
                region=next(r for r in ctx.data['hoi']['merged_temporal_regions'] if r['region_number']==s['parent_hoi_region_id'])
                observed=region.get('observed_regions',[region])
                for part in observed:
                    a=max(item['start_time'],part['start_frame']/ctx.data['metadata']['fps'],s['start_time_seconds'])
                    b=min(item['end_time'],(part['end_frame']+1)/ctx.data['metadata']['fps'],s['end_time_seconds'])
                    if b>a: periods.append(dict(start_time=a,end_time=b))
            item['evidence_periods']=periods
    InputProcedure.model_validate(result)
    ctx.data['procedure']=result
    ctx.data['procedure_path']=save(folder/'procedure.json',result)
    meta=read(inference_folder/'inference_metadata.json')
    tool_audit=read(inference_folder/meta['attempts'][-1]['normalization_audit'])
    save(folder/'validation_audit.json',dict(validation_success=True,source_segments=list(motion),
        uncertainty_preserved=True,semantic_wording_rewritten=tool_audit['repair_applied'],
        tool_identity_normalization=tool_audit,normalization_audit=normalization_audit))
    return [('procedure_json',ctx.data['procedure_path'])]
