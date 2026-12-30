"""Scoped unresolved-tool canonicalization; no inference or historical fixtures."""
import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
from app.services.pipeline.common import Ollama,DEEPSEEK,PipelineError,read,research_available
from app.services.pipeline.procedure_reasoning import normalize_tool_identity,normalized,validate,schema


def evidence():
    return dict(tool_identity=dict(unresolved=True,semantic_candidate='hex wrench',localization_candidate='skate tool'),
        segments={'R1-S1':dict(start_time=0.,end_time=1.,visual=dict(hand_action='manipulating',tool_motion='moving',visible_change='tool moves',uncertainty='Exact operation uncertain.'))})


def draft(name='handheld tool'):
    return dict(procedure_title='Observed Tool Interaction Draft',procedure_summary='Evidence-based draft; identity unresolved.',target_object='wheel assembly',
        tools=[dict(name=name,identity_status='unresolved',evidence='Visible tool silhouette.',uncertainty='Tool identity unresolved; rotation direction uncertain.')],
        procedure_steps=[dict(step_number=1,instruction=f'Use the {name} to manipulate the wheel assembly.',action=f'Manipulate with the {name}',tool=name,target='wheel assembly',start_time=0.,end_time=1.,source_segments=['R1-S1'],evidence_summary='Visible hand and tool motion.',uncertainty='Rotation direction uncertain.',confidence_level='low')],supporting_transitions=[],unresolved_observations=['Identity remains unresolved.'])


class ProcedureToolNormalizationTests(unittest.TestCase):
    def test_unresolved_hex_wrench_canonicalized_consistently(self):
        value,audit=normalize_tool_identity(draft('hex wrench'),evidence())
        self.assertEqual(value['tools'][0]['name'],'handheld tool')
        for field in ('instruction','action','tool'):self.assertNotIn('hex wrench',value['procedure_steps'][0][field])
        self.assertIn('handheld tool',value['procedure_steps'][0]['instruction']);self.assertTrue(audit['repair_applied'])
        self.assertEqual(validate(value,evidence()),[])

    def test_unresolved_skate_tool_canonicalized(self):
        value,audit=normalize_tool_identity(draft('skate tool'),evidence())
        self.assertEqual(value['tools'][0]['name'],'handheld tool');self.assertEqual(value['procedure_steps'][0]['tool'],'handheld tool')
        self.assertEqual(validate(value,evidence()),[])

    def test_already_generic_is_unchanged(self):
        original=draft();value,audit=normalize_tool_identity(original,evidence())
        self.assertEqual(value,original);self.assertFalse(audit['repair_applied'])

    def test_candidate_evidence_and_uncertainty_retained(self):
        original=draft('hex wrench');original['tools'][0]['evidence']='Candidate hex wrench, competing skate tool.'
        value,audit=normalize_tool_identity(original,evidence())
        self.assertEqual(value['tools'][0]['evidence'],original['tools'][0]['evidence'])
        self.assertTrue(value['tools'][0]['uncertainty'].startswith(original['tools'][0]['uncertainty']))
        self.assertIn('hex wrench',value['tools'][0]['uncertainty']);self.assertIn('skate tool',audit['upstream_candidates'])
        self.assertFalse(audit['identity_confirmed_by_repair']);self.assertEqual(value['tools'][0]['identity_status'],'unresolved')

    def test_resolved_specific_tool_preserved(self):
        upstream=evidence();upstream['tool_identity']['unresolved']=False
        original=draft('hex wrench');original['tools'][0]['identity_status']='confirmed'
        value,audit=normalize_tool_identity(original,upstream)
        self.assertEqual(value,original);self.assertFalse(audit['repair_applied'])

    def test_unrelated_wording_targets_and_annotations_unchanged(self):
        original=draft('hex wrench');before=copy.deepcopy(original)
        value,_=normalize_tool_identity(original,evidence());step=value['procedure_steps'][0]
        self.assertEqual(step['instruction'],'Use the handheld tool to manipulate the wheel assembly.')
        for field in ('target','start_time','end_time','source_segments','evidence_summary','confidence_level'):
            self.assertEqual(step[field],before['procedure_steps'][0][field])
        self.assertEqual(value['unresolved_observations'],before['unresolved_observations']);self.assertEqual(original,before)

    @unittest.skipUnless(research_available('build_vlm_segment_interpretations'), 'The research scripts are not included in this repository')
    def test_real_client_preserves_raw_and_links_normalization_audit(self):
        raw=json.dumps(draft('hex wrench'),indent=2,ensure_ascii=False)
        client=Ollama();client.session.close();client.session=Mock()
        response=Mock();response.json.return_value=dict(message=dict(content=raw),done_reason='stop');client.session.post.return_value=response
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);value=client.interpret(DEEPSEEK,'Test',schema(['R1-S1']),lambda d:validate(d,evidence()),folder,normalizer=lambda d:normalize_tool_identity(d,evidence()))
            self.assertEqual((folder/'attempt_1_raw.txt').read_bytes(),raw.encode('utf-8'))
            self.assertEqual(read(folder/'attempt_1_response.json')['message']['content'],raw)
            audit=read(folder/'attempt_1_normalization.json');self.assertTrue(audit['repair_applied']);self.assertTrue(audit['validation_success'])
            self.assertEqual(audit['source_raw_sha256'],hashlib.sha256(raw.encode()).hexdigest())
            self.assertEqual(read(folder/'attempt_1_normalized.json'),value)
            self.assertTrue(read(folder/'inference_metadata.json')['attempts'][0]['deterministic_repair_applied'])

    @unittest.skipUnless(research_available('build_generic_procedure'), 'The research scripts are not included in this repository')
    def test_post_normalization_passes_unchanged_strict_contract(self):
        original=draft('skate tool');self.assertTrue(validate(original,evidence()))
        value,_=normalize_tool_identity(original,evidence());self.assertEqual(validate(normalized(value,evidence())[0],evidence()),[])

    def test_malformed_structure_and_invalid_status_remain_rejected(self):
        for mutate in (lambda d:d.update(tools=None),lambda d:d['tools'][0].update(identity_status='confirmed'),lambda d:d['procedure_steps'][0].update(instruction=None)):
            original=draft('hex wrench');mutate(original);value,audit=normalize_tool_identity(original,evidence())
            self.assertEqual(value,original);self.assertFalse(audit['repair_applied']);self.assertTrue(validate(value,evidence()))

    def test_unknown_tool_not_blindly_generalized(self):
        original=draft('unrelated tool');value,audit=normalize_tool_identity(original,evidence())
        self.assertEqual(value,original);self.assertFalse(audit['repair_applied']);self.assertTrue(validate(value,evidence()))

    def test_word_boundaries_case_and_longest_alias(self):
        original=draft('HEX WRENCH');original['procedure_steps'][0]['action']='Manipulate; avoid wrenching assumptions.'
        value,_=normalize_tool_identity(original,evidence())
        self.assertEqual(value['procedure_steps'][0]['action'],original['procedure_steps'][0]['action'])
        self.assertEqual(value['tools'][0]['name'],'handheld tool')

    def test_idempotence(self):
        first,_=normalize_tool_identity(draft('hex wrench'),evidence());again,audit=normalize_tool_identity(first,evidence())
        self.assertEqual(first,again);self.assertFalse(audit['repair_applied'])

    def test_explicit_ambiguity_and_conflict_without_resolution(self):
        for state in (dict(status='ambiguous'),dict(status='uncertain'),dict()):
            upstream=evidence();upstream['tool_identity'].pop('unresolved');upstream['tool_identity'].update(state)
            value,audit=normalize_tool_identity(draft('hex wrench'),upstream)
            self.assertEqual(value['tools'][0]['name'],'handheld tool');self.assertTrue(audit['upstream_unresolved'])

    def test_title_summary_are_generic_but_evidence_is_not_rewritten(self):
        original=draft('hex wrench');original['procedure_title']='Hex wrench interaction draft';original['procedure_summary']='Draft of skate tool manipulation; identity uncertain.'
        value,_=normalize_tool_identity(original,evidence())
        self.assertEqual(value['procedure_title'],'handheld tool interaction draft');self.assertIn('handheld tool',value['procedure_summary'])
        self.assertEqual(value['procedure_steps'][0]['evidence_summary'],original['procedure_steps'][0]['evidence_summary'])


    def test_readonly_candidate_evidence_exposed_without_writing_source(self):
        from app.services.procedure_review import read_tool_resolution_evidence
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);packet=root/'evidence_packet.json';raw=json.dumps(evidence(),indent=2).encode()
            packet.write_bytes(raw);value=read_tool_resolution_evidence(str(root/'procedure.json'))
            self.assertEqual(value,evidence()['tool_identity']);self.assertEqual(packet.read_bytes(),raw)
            self.assertNotIn('file_path',value)

    def test_readonly_candidate_evidence_missing_or_malformed_is_not_invented(self):
        from app.services.procedure_review import read_tool_resolution_evidence
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=str(root/'procedure.json')
            self.assertIsNone(read_tool_resolution_evidence(source))
            for value in ([],{},dict(tool_identity=None),dict(tool_identity=dict(unresolved='yes'))):
                (root/'evidence_packet.json').write_text(json.dumps(value))
                self.assertIsNone(read_tool_resolution_evidence(source))


if __name__=='__main__':unittest.main()
