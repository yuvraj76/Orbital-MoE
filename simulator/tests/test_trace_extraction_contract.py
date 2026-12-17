"""CPU checks of extractor helpers against the simulator's actual trace reader."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

SIMULATOR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR / 'core'))
from fedmoe.trace import load_trace_file

EXTRACTOR = SIMULATOR.parent / 'trace_extraction' / 'extract_mixtral_traces.py'
spec = importlib.util.spec_from_file_location('trace_extractor_contract', EXTRACTOR)
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)


class RouteGrid:
    """The scalar/slice interface consumed by the post-routing helpers."""
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self.rows[key[0]][key[1]]
        return RouteGrid(self.rows[key]) if isinstance(key, slice) else self.rows[key]


class TraceExtractionContract(unittest.TestCase):
    def test_default_arguments_and_invalid_settings(self):
        args = extractor.parse_args([])
        self.assertEqual((args.prompts_per_class, args.prefill_microbatch,
                          args.prefill_pair_groups, args.max_context), (8, 32, 1, 1024))
        self.assertEqual(args.decode_budgets, '16,64,128')
        invalid = [
            ['--prompts-per-class', '0'], ['--prompts-per-class', '-1'],
            ['--prefill-microbatch', '0'], ['--prefill-microbatch', '-1'],
            ['--prefill-pair-groups', '0'], ['--prefill-pair-groups', '2'],
            ['--max-context', '256'], ['--decode-budgets', '16,-1'],
            ['--decode-budgets', '16,16'], ['--decode-budgets', ''],
            ['--decode-budgets', 'not-a-number'],
        ]
        for argv in invalid:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    extractor.parse_args(argv)
                self.assertEqual(error.exception.code, 2)
        self.assertEqual(extractor.parse_args(['--decode-budgets', '0,16']).decode_budgets, '0,16')

    def test_full_layer_prefill_and_decode_are_accepted_by_replay(self):
        routes = []
        for layer in range(32):
            # Different layer routing proportions must not lose prompt tokens.
            first_pair = [0, 1] if layer % 2 == 0 else [2, 3]
            ids = [first_pair, first_pair, [4, 5], [6, 7], [6, 7]]
            routes.append((RouteGrid(ids), RouteGrid([[.6, .3]] * 5)))
        prefill = extractor.prefill_stages(routes, 5, 3, 4096, 2)
        token_routes = [[(RouteGrid([[0, 1]]), RouteGrid([[.6, .3]]))
                         for _ in range(32)] for _ in range(2)]
        decode = extractor.decode_stages(token_routes, 4096, 2)
        row = dict(trace_id='helper-contract', workload_class='short', prompt_tokens=5,
                   decode_tokens=2, generated_token_ids=[11, 12], stages=prefill + decode)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trace.jsonl'
            path.write_text(json.dumps(row) + '\n', encoding='utf-8')
            templates, profile = load_trace_file(path)
        self.assertEqual(profile['records_rejected'], 0)
        self.assertEqual(len(templates), 1)
        template = templates[0]
        self.assertEqual(len(template.stages), 128)
        self.assertEqual(template.logical_groups, 4)
        groups = [template.stages[index:index + 32] for index in range(0, 128, 32)]
        for group in groups:
            self.assertEqual([stage.layer_id for stage in group], list(range(32)))
        self.assertEqual([group[0].phase for group in groups], ['prefill', 'prefill', 'decode', 'decode'])
        self.assertEqual([group[0].token_count for group in groups], [3, 2, 1, 1])
        self.assertEqual([group[0].context_start_tokens for group in groups], [0, 3, 5, 6])
        self.assertEqual(sum(group[0].token_count for group in groups[:2]), 5)
        self.assertTrue(all(stage.hidden_state_bytes == stage.token_count * 8192
                            for stage in template.stages))

    def test_unsafe_prefill_helper_settings_fail_before_emitting_rows(self):
        for microbatch, pair_groups in ((0, 1), (-1, 1), (32, 0), (32, 2)):
            with self.subTest(microbatch=microbatch, pair_groups=pair_groups):
                with self.assertRaises(ValueError):
                    extractor.prefill_stages([], 4, microbatch, 4096, 2, pair_groups)


if __name__ == '__main__':
    unittest.main(verbosity=2)
