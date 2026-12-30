"""Tool-refinement consistency repair; no model inference or historical files."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from app.services.pipeline.common import Ollama, PipelineError, QWEN, read, research, research_available


def candidate():
    return dict(primary_candidate='candidate A',alternative_candidates=['candidate B'],
        generic_category='handheld object',visual_evidence='Visible shape only.',
        identity_confidence='low',uncertainty='Exact identity remains unresolved.',
        recommended_grounding_dino_prompts=['candidate A','candidate B'])


@unittest.skipUnless(research_available('refine_tool_identity'), 'The research scripts are not included in this repository')
class ToolRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.refine=research('refine_tool_identity')

    def validate(self,value):
        try:self.refine.parse(json.dumps(value));return []
        except (ValueError,TypeError) as error:return [str(error)]

    def client(self,responses):
        client=Ollama();client.session.close();client.session=Mock()
        outputs=[]
        for value,reason in responses:
            response=Mock();response.json.return_value={'message':{'content':value if isinstance(value,str) else json.dumps(value)},'done_reason':reason}
            outputs.append(response)
        client.session.post.side_effect=outputs
        return client

    def test_present_recommendations_unchanged(self):
        original=candidate();value,audit=self.refine.normalize(original)
        self.assertEqual(value,original);self.assertFalse(audit['repair_applied'])
        self.assertEqual(self.validate(value),[])

    def test_missing_recommendation_appended_verbatim_without_semantic_changes(self):
        original=candidate();original['recommended_grounding_dino_prompts'].append('model-only name')
        snapshot=copy.deepcopy(original);value,audit=self.refine.normalize(original)
        self.assertEqual(original,snapshot)
        self.assertEqual(value['alternative_candidates'],['candidate B','model-only name'])
        self.assertTrue(audit['repair_applied']);self.assertEqual(self.validate(value),[])
        for key in original.keys()-{'alternative_candidates'}:self.assertEqual(value[key],original[key])

    def test_case_only_duplicates_removed_without_renaming_first_values(self):
        original=candidate();original['alternative_candidates']=['candidate B',' CANDIDATE b ','CANDIDATE A']
        original['recommended_grounding_dino_prompts']=['Candidate A','candidate B','CANDIDATE B']
        value,audit=self.refine.normalize(original)
        self.assertEqual(value['alternative_candidates'],['candidate B'])
        self.assertEqual(value['recommended_grounding_dino_prompts'],['Candidate A','candidate B'])
        self.assertEqual(self.validate(value),[]);self.assertTrue(audit['repair_applied'])

    def test_empty_or_null_recommendations_do_not_invent_candidates(self):
        for invalid in (None,[],[''],[None],['candidate A',None]):
            with self.subTest(invalid=invalid):
                original=candidate();original['recommended_grounding_dino_prompts']=invalid
                value,audit=self.refine.normalize(original)
                self.assertEqual(value,original);self.assertFalse(audit['repair_applied'])
                self.assertTrue(self.validate(value))

    def test_malformed_candidate_structure_still_rejected(self):
        for invalid in (None,'candidate B',{'name':'candidate B'},['candidate B',None]):
            with self.subTest(invalid=invalid):
                original=candidate();original['alternative_candidates']=invalid
                value,audit=self.refine.normalize(original)
                self.assertEqual(value,original);self.assertFalse(audit['repair_applied'])
                self.assertTrue(self.validate(value))

    def test_original_invariant_remains_strict(self):
        original=candidate();original['recommended_grounding_dino_prompts']=['model-only name']
        self.assertIn('Prompts not among proposed candidates',self.validate(original))
        value,_=self.refine.normalize(original)
        self.assertEqual(self.validate(value),[])

    def test_raw_response_preserved_and_repair_audited_in_real_client(self):
        original=candidate();original['recommended_grounding_dino_prompts'].append('model-only name')
        raw=json.dumps(original,indent=2,ensure_ascii=False);client=self.client([(raw,'stop')])
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            value=client.interpret(QWEN,self.refine.PROMPT,self.refine.SCHEMA,self.validate,
                folder,normalizer=self.refine.normalize)
            self.assertEqual((folder/'attempt_1_raw.txt').read_text(encoding='utf-8'),raw)
            self.assertEqual((folder/'attempt_1_raw.txt').read_bytes(),raw.encode('utf-8'))
            self.assertEqual(read(folder/'attempt_1_response.json')['message']['content'],raw)
            self.assertEqual(read(folder/'attempt_1_normalized.json'),value)
            audit=read(folder/'attempt_1_normalization.json')
            self.assertTrue(audit['repair_applied']);self.assertTrue(audit['validation_success'])
            self.assertEqual(audit['source_raw_sha256'],hashlib.sha256(raw.encode()).hexdigest())
            self.assertFalse(audit['invented_tool_names']);self.assertFalse(audit['identity_confirmed_by_repair'])
            metadata=read(folder/'inference_metadata.json')
            self.assertEqual(metadata['corrective_retries'],0)
            self.assertTrue(metadata['attempts'][0]['deterministic_repair_applied'])
            self.assertEqual(client.session.post.call_count,1)

    def test_repair_is_idempotent_and_preserves_uncertainty(self):
        original=candidate();original['recommended_grounding_dino_prompts'].append('model-only name')
        value,audit=self.refine.normalize(original);again,second_audit=self.refine.normalize(value)
        self.assertEqual(value,again);self.assertFalse(second_audit['repair_applied'])
        self.assertEqual(value['uncertainty'],original['uncertainty'])
        self.assertEqual(value['identity_confidence'],original['identity_confidence'])
        self.assertEqual(audit['operations'],[dict(operation='append_model_generated_recommendation',field='alternative_candidates',value='model-only name')])

    def test_repair_cannot_accept_incomplete_model_output(self):
        original=candidate();original['recommended_grounding_dino_prompts'].append('model-only name')
        client=self.client([(original,'length'),(original,'length')])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(PipelineError):
                client.interpret(QWEN,self.refine.PROMPT,self.refine.SCHEMA,self.validate,
                    directory,normalizer=self.refine.normalize)
            metadata=read(Path(directory)/'inference_metadata.json')
            self.assertTrue(all('Output incomplete' in a['validation_errors'] for a in metadata['attempts']))

    def test_other_invalid_fields_are_not_repaired_away(self):
        original=candidate();original['identity_confidence']='certain'
        original['recommended_grounding_dino_prompts'].append('model-only name')
        value,audit=self.refine.normalize(original)
        self.assertTrue(audit['repair_applied'])
        self.assertEqual(self.validate(value),['Invalid identity confidence'])


if __name__=='__main__':unittest.main()
