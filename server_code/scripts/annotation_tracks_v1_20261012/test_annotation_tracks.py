"""Behavioral safety tests for boundary alignment and source-limited copying."""
import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).parents[1]/'scripts'/'prepare_annotation_tracks.py'
if not path.exists():path=Path(__file__).parent/'prepare_annotation_tracks.py'
spec=importlib.util.spec_from_file_location('tracks',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class AlignmentTests(unittest.TestCase):
    def test_released_duplicate_IDs_keep_distinct_parent_IDs(self):
        self.assertNotEqual(m.parent_id('AggreFact','reused',1),m.parent_id('AggreFact','reused',2))

    def test_repeated_sentences_resolved_by_full_sequence(self):
        text='Same sentence.\nSame sentence.'
        positions,complete=m.align_units(text,['Same sentence.',' Same sentence. '])
        self.assertTrue(complete)
        self.assertEqual([(s,e) for s,e,_ in positions],[(0,14),(15,29)])

    def test_repeated_partial_sequence_does_not_pick_first(self):
        positions,complete=m.align_units('Same sentence. Extra. Same sentence.',['Same sentence.'])
        self.assertFalse(complete)
        self.assertEqual(positions,[(None,None,'unresolved')])

    def test_whitespace_positions_slice_original(self):
        text='  A  test.\n Another\t test.'
        positions,complete=m.align_units(text,['A test.','Another test.'])
        self.assertTrue(complete)
        self.assertEqual([text[s:e] for s,e,_ in positions],['A  test.','Another\t test.'])

    def test_copying_cannot_cross_document_boundary(self):
        copy=m.copying(['red apple','green pear'],'apple green')
        self.assertEqual(copy['coverage'],1)
        self.assertEqual(copy['density'],1)
        self.assertEqual(copy['novel_bigram_ratio'],1)
        self.assertFalse(copy['full_source_match'])

    def test_copying_longest_fragment(self):
        copy=m.copying(['a b c d','b c x'],'b c d')
        self.assertEqual(copy['fragments'],[3])
        self.assertEqual(copy['density'],3)
        self.assertTrue(copy['full_source_match'])

    def test_unmatched_words_do_not_inflate_copy_coverage(self):
        copy=m.copying(['a b c'],'x a b y')
        self.assertEqual(copy['coverage'],.5)
        self.assertEqual(copy['density'],1)

    def test_casefold_is_analysis_only(self):
        self.assertTrue(m.copying(['Alpha BETA'],'alpha beta')['full_source_match'])

    def test_semantic_label_does_not_invent_grounding(self):
        mapping={('UniSumEval','EntE'):{'unified_grounding_type':'','unified_semantic_type':'entity_attribution','native_only_type':''}}
        out=m.mapped_types('UniSumEval',['EntE'],mapping)
        self.assertEqual(out['unified_grounding_types'],[])
        self.assertEqual(out['unified_semantic_types'],['entity_attribution'])
        self.assertEqual(out['grounding_mapping_state'],'unknown')

    def test_Verigray_case_alias_retains_native_value(self):
        raw={'dataset':'VeriGray','annotation':{'sentences':[{'annotation':'out-dependent','text':'Some fact.','range':[0,10]}]}}
        unit=m.native_units(raw)[0]
        self.assertEqual(unit['label'],'Unsupported')
        self.assertEqual(unit['types'],['Out-Dependent'])
        self.assertEqual(unit['native']['annotation'],'out-dependent')


if __name__=='__main__':unittest.main()
