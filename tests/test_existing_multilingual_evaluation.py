"""Focused checks for coordinate alignment and descriptive statistics."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/evaluate_existing_multilingual.py'
spec = importlib.util.spec_from_file_location('existing_multilingual_eval', SCRIPT)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class ExistingMultilingualEvaluationTests(unittest.TestCase):
    def test_disjoint_top_sets_and_reverse_ranks(self):
        a = {(0, i): float(i) for i in range(4)}
        b = {(0, i): float(3-i) for i in range(4)}
        result = evaluation.compare_scores(a, b, [2, 10])
        self.assertEqual(result['top_k']['2']['common_count'], 0)
        self.assertEqual(result['top_k']['2']['jaccard'], 0)
        self.assertEqual(result['top_k']['10']['effective_k'], 4)
        self.assertAlmostEqual(result['spearman'], -1)
        self.assertAlmostEqual(result['kendall_tau_b'], -1)

    def test_missing_coordinates_do_not_become_zero_scores(self):
        with self.assertRaisesRegex(ValueError, 'equal'):
            evaluation.compare_scores({(0, 0): 1.0}, {(0, 1): 1.0}, [1])

    def test_ties_are_deterministic_and_constant_ranks_are_null(self):
        a = {(0, 2): 1.0, (0, 1): 1.0, (0, 0): 1.0}
        result = evaluation.compare_scores(a, dict(reversed(list(a.items()))), [1])
        self.assertEqual(result['top_k']['1']['common'], ['0/0'])
        self.assertEqual(result['top_k']['1']['boundary_tie_first'], 3)
        self.assertIsNone(result['spearman'])
        json.dumps(result, allow_nan=False)

    def test_role_projection_means_and_rejects_varying_positions(self):
        task = {'prompts': [{'id': 'a', 'answer_position': 2}, {'id': 'b', 'answer_position': 2}],
                'component_scope': {'layers': [0]}}
        maps = {'a': {'io': [0, 1]}, 'b': {'io': [0, 1]}}
        scores = {(0, 0): 2.0, (0, 1): 4.0, (0, 2): 8.0}
        result = evaluation.semantic_grid(scores, task, maps, ['io', 'end'])
        self.assertEqual(result, {(0, 'io'): 3.0, (0, 'end'): 8.0})
        maps['b']['io'] = [1]
        with self.assertRaisesRegex(ValueError, 'vary'):
            evaluation.semantic_grid(scores, task, maps, ['io', 'end'])

    def test_partial_head_roles_preserve_sign_and_missing_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'heads.json'
            path.write_text(json.dumps({'lang': 'en', 'n_layers': 1, 'n_heads': 2, 'n': 3,
                'all_pos': {'L0H0': 1, 'L0H1': -2}, 'top_heads': ['L0H0'],
                'per_position': {'L0H0': {'io': -2, 'end': 6}}}))
            row = evaluation.load_source('B', 'en', {'format': 'head_scores',
                'sources': {'en': {'scores': str(path)}}}, ['io', 'place', 'end'])
            self.assertEqual(row['role_signed_mean']['io'], -2)
            self.assertEqual(row['role_share']['io'], 0.25)
            self.assertNotIn('place', row['role_share'])
            self.assertEqual(row['scores'][(0, 1)], -2)

    def test_output_directories_never_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = evaluation.reserve_directory(Path(tmp))
            second = evaluation.reserve_directory(Path(tmp))
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir() and second.is_dir())


if __name__ == '__main__':
    unittest.main()
