"""The Word and PDF export must work without any files from outside this repository."""
import json
import tempfile
import unittest
from pathlib import Path

from app.services.draft_export import existing_renderer
from app.services.pipeline.document_generation import render_procedure


class DocumentExportTests(unittest.TestCase):
    def test_saved_procedure_becomes_word_and_pdf(self):
        step = dict(step_number=1, instruction='Turn the screw.', instruction_en='Turn the screw.',
                    instruction_ms='Pusingkan skru.', action='MANIPULATE', tool='screwdriver', target='screw',
                    start_time=0.0, end_time=2.0, confidence_level='medium', evidence_summary='Visible hand motion.',
                    uncertainty='None.', evidence_periods=[], warnings=[])
        source = dict(procedure_title='Sample procedure', procedure_summary='A short sample.',
                      tools=[dict(name='screwdriver', evidence='Visible.', identity_status='candidate', uncertainty='None.')],
                      procedure_steps=[step], supporting_transitions=[], unresolved_observations=[])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'procedure.json'
            path.write_text(json.dumps(source), encoding='utf-8')
            result = render_procedure(source, path, Path(directory) / 'documents')
            self.assertEqual(result['docx'].read_bytes()[:2], b'PK')
            self.assertEqual(result['pdf'].read_bytes()[:4], b'%PDF')

    def test_draft_export_finds_its_renderer(self):
        renderer = existing_renderer()
        for name in ('NOTE', 'word_document', 'pdf_document'):
            self.assertTrue(hasattr(renderer, name))


if __name__ == '__main__':
    unittest.main()
