"""Synthetic fixtures only; no jobs, inference, historical answers or DB writes."""
import copy
import hashlib
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as Obj
from uuid import uuid4
from app.services.semantic_consistency import action_tags,assess_step,annotate,load_evidence
from app.services import procedure_review


def source(action='manipulating',sid='S1',start=0,end=1):
    return {sid:dict(start_time=start,end_time=end,interpretation=dict(
        interaction_state=action,hand_action=action,tool_motion=action,
        visible_change='Visible motion.',possible_action='',uncertainty='Direction uncertain.'))}


def step(action='Manipulate the handheld tool.',ids=None,start=0,end=1):
    return dict(id=str(uuid4()),step_number=1,instruction=action,action=action,
        tool='handheld tool',target='target',start_time=start,end_time=end,
        confidence_level='high',evidence_summary='Visible motion.',uncertainty='',
        evidence_periods=[dict(start_time=start,end_time=end)],source_references={'source_segments':ids or ['S1']})


class SemanticConsistencyTests(unittest.TestCase):
    def check(self,qwen,current):return assess_step(step(current),source(qwen))['status']

    def test_manipulation_agrees(self):self.assertEqual(self.check('manipulating','Manipulate tool.'),'CONSISTENT')

    def test_engage_and_manipulate_compatible_with_manipulation(self):
        self.assertEqual(self.check('manipulating','Engage and manipulate tool.'),'CONSISTENT')

    def test_withdrawal_agrees(self):self.assertEqual(self.check('withdrawing','Withdraw tool.'),'CONSISTENT')

    def test_withdraw_vs_engage_manipulate_disagrees(self):
        self.assertEqual(self.check('withdrawing','Engage and manipulate tool.'),'SEMANTIC_DISAGREEMENT')

    def test_manipulate_vs_withdraw_disagrees(self):
        self.assertEqual(self.check('manipulating','Withdraw tool.'),'SEMANTIC_DISAGREEMENT')

    def test_undetermined_upstream_is_insufficient(self):
        self.assertEqual(self.check('unclear','Manipulate tool.'),'INSUFFICIENT_EVIDENCE')

    def test_mixed_linked_sources_are_not_voted(self):
        evidence={**source('manipulating'),**source('withdrawing','S2',1,2)}
        value=assess_step(step('Withdraw tool.',['S1','S2'],0,2),evidence)
        self.assertEqual(value['status'],'INSUFFICIENT_EVIDENCE');self.assertIn('mixed',value['note'])

    def test_unknown_or_missing_mapping_never_falls_back_to_text(self):
        value=step('Withdraw tool.');value['source_references']={}
        self.assertEqual(assess_step(value,source('withdrawing'))['status'],'INSUFFICIENT_EVIDENCE')
        value['source_references']={'source_segments':['absent']}
        self.assertEqual(assess_step(value,source('withdrawing'))['status'],'INSUFFICIENT_EVIDENCE')

    def test_mismatching_times_are_insufficient(self):
        self.assertEqual(assess_step(step('Withdraw tool.',end=2),source('withdrawing'))['status'],'INSUFFICIENT_EVIDENCE')

    def test_scores_do_not_choose_truth(self):
        evidence=source('withdrawing');evidence['S1']['interpretation']['action_confidence']=.99
        first=assess_step(step(),evidence);evidence['S1']['interpretation']['action_confidence']=.01
        self.assertEqual(first['status'],assess_step(step(),evidence)['status'])

    def test_negation_and_hypotheticals_do_not_support_opposition(self):
        for text in ('not withdrawing','may withdraw','uncertain whether inserting'):
            self.assertEqual(action_tags(text),['UNDETERMINED'])
        self.assertEqual(action_tags('Do not withdraw. Manipulate tool.'),['MANIPULATE'])

    def test_small_explicit_tag_dictionary(self):
        self.assertEqual(action_tags('Insert, rotate, pull away, reposition, transition.'),
            ['ENGAGE','MANIPULATE','WITHDRAW','REPOSITION','TRANSITION'])
        self.assertEqual(action_tags('wrench wheel skate unknown noun'),['UNDETERMINED'])

    def test_tentative_hypothesis_does_not_override_observed_fields(self):
        evidence=source('unknown');evidence['S1']['interpretation']['possible_action']='withdrawing'
        self.assertEqual(assess_step(step(),evidence)['status'],'INSUFFICIENT_EVIDENCE')

    def test_mixed_phases_within_one_source_are_insufficient(self):
        self.assertEqual(self.check('engaging and withdrawing','Withdraw tool.'),'INSUFFICIENT_EVIDENCE')

    def test_nonopposed_disjoint_concepts_are_insufficient(self):
        self.assertEqual(self.check('repositioning','Manipulate tool.'),'INSUFFICIENT_EVIDENCE')

    def test_generic_overlap_cannot_hide_opposed_phases(self):
        self.assertEqual(self.check('withdrawing and manipulating','Engage and manipulate tool.'),'INSUFFICIENT_EVIDENCE')


class ComputedReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)/'job'
        self.path=self.root/'procedure/procedure.json';self.path.parent.mkdir(parents=True)
        original=step();self.original=copy.deepcopy(original)
        doc=dict(procedure_title='Synthetic fixture',procedure_summary='Draft.',target_object='target',
            tools=[dict(name='handheld tool',identity_status='confirmed',evidence='Synthetic.',uncertainty='')],
            procedure_steps=[{**{k:v for k,v in original.items() if k not in ('id','source_references')},'source_segments':['S1']}],
            supporting_transitions=[],unresolved_observations=[])
        self.path.write_text(json.dumps(doc),encoding='utf-8')
        semantic=self.root/'semantic_interpretation/semantic_interpretation.json';semantic.parent.mkdir()
        self.semantic=semantic
        semantic.write_text(json.dumps({'segments':[dict(segment_id='S1',start_time_seconds=0,end_time_seconds=1,interpretation=dict(segment_id='S1',**source('withdrawing')['S1']['interpretation']))]}))
        motion=self.root/'motion_segmentation/motion_segments.json';motion.parent.mkdir()
        motion.write_text(json.dumps({'regions':[{'consolidated_segments':[dict(segment_id='S1',start_time_seconds=0,end_time_seconds=1)]}]}))
        self.raw=semantic.parent/'raw.txt';self.raw.write_bytes(b'{"hand_action":"withdrawing"}\n')
        now=datetime(2026,1,1)
        self.proc=Obj(id=str(uuid4()),video_id=str(uuid4()),title='Synthetic fixture',summary='Draft.',target_object='target',
            review_status='reviewed',reviewed_at=now,created_at=now,updated_at=now,docx_path=None,pdf_path=None,
            source_json_path=str(self.path),steps=[Obj(**original)],tools=[Obj(id=str(uuid4()),**doc['tools'][0])],
            supporting_transitions=[],unresolved_observations=[])
        self.hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.rglob('*') if p.is_file()}

    def tearDown(self):
        self.assertTrue(all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in self.hashes.items()))
        self.temp.cleanup()

    def test_disagreement_triggers_review_without_rejecting_procedure(self):
        value=procedure_review.read(self.proc,detail=True)
        self.assertTrue(value.review_recommended);self.assertIn('semantic_disagreement',value.review_reasons)
        self.assertEqual(value.semantic_consistency['status'],'REVIEW_RECOMMENDED')
        self.assertEqual(value.steps[0].semantic_consistency['status'],'SEMANTIC_DISAGREEMENT')

    def test_existing_unresolved_tool_reason_is_retained(self):
        self.proc.tools[0].identity_status='unresolved'
        value=procedure_review.read(self.proc,detail=True)
        self.assertIn('semantic_disagreement',value.review_reasons);self.assertIn('unresolved_tool_identity',value.review_reasons)

    def test_human_edit_recomputes_without_changing_evidence_or_original_draft(self):
        before=procedure_review.read(self.proc,detail=True)
        procedure_review.edit(self.proc,self.proc.steps[0],dict(instruction='Withdraw handheld tool.',action='withdrawing'))
        after=procedure_review.read(self.proc,detail=True)
        self.assertEqual(after.steps[0].semantic_consistency['status'],'CONSISTENT')
        self.assertNotIn('semantic_disagreement',after.review_reasons)
        self.assertEqual(before.original_ai,after.original_ai);self.assertEqual(after.review_status,'draft')
        self.assertIsNone(after.reviewed_at)

    def test_read_does_not_mutate_current_wording_or_raw_qwen(self):
        before=copy.deepcopy(vars(self.proc.steps[0]));raw=self.raw.read_bytes()
        procedure_review.read(self.proc,detail=True)
        self.assertEqual(vars(self.proc.steps[0]),before);self.assertEqual(self.raw.read_bytes(),raw)

    def test_procedure_summary_insufficient_when_any_source_is_unknown(self):
        self.proc.steps[0].source_references={'source_segments':['missing']}
        value=procedure_review.read(self.proc,detail=True)
        self.assertEqual(value.semantic_consistency['status'],'INSUFFICIENT_EVIDENCE')
        self.assertNotIn('semantic_disagreement',value.review_reasons)

    def test_duplicate_or_malformed_evidence_fails_closed(self):
        # In-memory loader result is independent of files; malformed mappings
        # remain insufficient rather than guessing a temporal relationship.
        value=step();value['source_references']={'source_segments':['S1','S1']}
        self.assertEqual(assess_step(value,load_evidence(self.path))['status'],'INSUFFICIENT_EVIDENCE')

    def test_malformed_or_stale_artifact_is_insufficient(self):
        original=self.semantic.read_bytes()
        data=json.loads(original)
        try:
            for mutation in ('malformed','time_mismatch','duplicate'):
                value=copy.deepcopy(data)
                if mutation=='malformed':value['segments'][0]['interpretation']['hand_action']={'not':'text'}
                if mutation=='time_mismatch':value['segments'][0]['end_time_seconds']=9
                if mutation=='duplicate':value['segments'].append(copy.deepcopy(value['segments'][0]))
                self.semantic.write_text(json.dumps(value))
                self.assertEqual(assess_step(step(),load_evidence(self.path))['status'],'INSUFFICIENT_EVIDENCE')
        finally:self.semantic.write_bytes(original)

    def test_computed_metadata_cannot_be_saved_as_human_evidence(self):
        from app.schemas.procedure import StepPatch,ProcedurePatch
        from pydantic import ValidationError
        for cls,field in ((StepPatch,'semantic_consistency'),(StepPatch,'review_reasons'),(ProcedurePatch,'review_reasons')):
            with self.assertRaises(ValidationError):cls.model_validate({field:[]})


if __name__=='__main__':unittest.main()
