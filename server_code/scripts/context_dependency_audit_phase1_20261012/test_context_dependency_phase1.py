import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('context_audit', Path(__file__).parents[1] / 'scripts/audit_context_dependency_phase1.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ContextRiskTests(unittest.TestCase):
    def categories(self, text):
        return {r['category'] for r in audit.text_risks(text, text, 0, len(text))}

    def test_plain_sentence_not_marked(self):
        self.assertEqual(self.categories('Alice bought a red car.'), set())

    def test_relative_that_not_mislabeled_as_pronoun(self):
        self.assertNotIn('pronoun_reference', self.categories('Alice said that Bob won.'))

    def test_third_person(self):
        self.assertIn('pronoun_reference', self.categories('She won the award.'))

    def test_overlap_allowed(self):
        self.assertTrue({'pronoun_reference', 'cross_sentence_link', 'ellipsis'} <= self.categories('However, they did so.'))

    def test_speaker_deixis(self):
        self.assertIn('pronoun_reference', self.categories('We will return tomorrow.'))

    def test_ellipsis_unicode(self):
        self.assertIn('ellipsis', self.categories('Alice bought… a red car.'))

    def test_boundary_imbalance_is_risk_not_exclusion(self):
        self.assertIn('sentence_boundary', self.categories('Alice bought a car (red.'))

    def test_exact_slice_failure(self):
        hits = audit.text_risks('Alice won.', 'Bob lost.', 0, 9)
        self.assertIn('target_slice_mismatch', {h['rule'] for h in hits})

    def test_hit_offsets_recover_text(self):
        t = 'However, she did so.'
        for h in audit.text_risks(t, t, 0, len(t)):
            if h['start'] is not None:
                self.assertEqual(t[h['start']:h['end']], h['text'])

    def test_gold_blind_function_signature(self):
        import inspect
        self.assertEqual(list(inspect.signature(audit.text_risks).parameters), ['text', 'summary', 'start', 'end', 'splitter'])

    def test_sampling_determinism_and_sparse_fill(self):
        rows = []
        for ds in audit.DATASETS:
            for i in range(180):
                rows.append({'dataset': ds, 'target_id': ds + str(i), 'parent_id': ds + str(i),
                             'domain': 'test', 'D_bin': '<=512', 'target_bin': '17-32', 'generator': 'model',
                             'risk_categories': [audit.CATEGORIES[i % 4]] if i < 120 else []})
        a, allocation = audit.choose_pilot(rows)
        b, _ = audit.choose_pilot(list(reversed(rows)))
        self.assertEqual(a, b)
        self.assertEqual(len(a), 600)
        self.assertEqual(len(allocation), 20)


if __name__ == '__main__':
    unittest.main()
