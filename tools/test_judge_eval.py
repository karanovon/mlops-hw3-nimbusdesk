import unittest

import judge_eval as judge

PRICING = {'currency': 'USD', 'input_per_million': .75, 'cached_input_per_million': .075,
           'output_per_million': 4.5, 'embedding_input_per_million': .02,
           'source': 'frozen-test-prices', 'checked_on': '2026-12-12'}
GRADE = {'facts_score_0_to_2': 2, 'source_support_score_0_to_2': 2,
         'effects_satisfied': True, 'rationale': 'Все обязательные факты подтверждены.'}


class JudgeTests(unittest.TestCase):
    def test_partial_score_is_not_full_success(self):
        self.assertFalse(judge.validate_grade({**GRADE, 'facts_score_0_to_2': 1})['semantic_pass'])

    def test_boolean_is_not_a_score(self):
        with self.assertRaises(ValueError):
            judge.validate_grade({**GRADE, 'facts_score_0_to_2': True})

    def test_extra_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            judge.validate_grade({**GRADE, 'semantic_pass': True})

    def test_grade_does_not_override_mechanical_failure(self):
        row = {'attempts': [{'grade': judge.validate_grade(GRADE), 'estimated_cost': {'amount': .001, 'complete': True}}],
               'mechanical_pass': False}
        summary = judge.summarize([row])
        self.assertEqual(summary['semantic_passes'], 1)
        self.assertEqual(summary['full_successes'], 0)
        self.assertEqual(summary['full_scenario_success'], 0)

    def test_missing_grade_is_not_counted_as_a_negative_semantic_judgement(self):
        row = {'attempts': [{'grade': None, 'estimated_cost': {'amount': None, 'complete': False}}],
               'mechanical_pass': True}
        summary = judge.summarize([row])
        self.assertIsNone(summary['full_scenario_success'])
        self.assertFalse(summary['judge_cost_complete'])

    def test_retry_costs_are_retained(self):
        row = {'attempts': [{'grade': None, 'estimated_cost': {'amount': .002, 'complete': True}},
                            {'grade': judge.validate_grade(GRADE), 'estimated_cost': {'amount': .003, 'complete': True}}],
               'mechanical_pass': True}
        summary = judge.summarize([row])
        self.assertEqual(summary['judge_api_calls_including_retries'], 2)
        self.assertAlmostEqual(summary['judge_known_cost_usd'], .005)

    def test_invalid_json_keeps_known_provider_usage(self):
        def caller(payload, key):
            return {'model': 'test', 'usage': {'prompt_tokens': 10, 'completion_tokens': 10},
                    'choices': [{'finish_reason': 'stop', 'message': {'content': 'not JSON'}}]}, 'test-id'
        row = judge.judge_attempt({}, 'test-secret', PRICING, caller=caller)
        self.assertIsNone(row['grade'])
        self.assertGreater(row['estimated_cost']['amount'], 0)
        self.assertTrue(row['estimated_cost']['complete'])

    def test_large_input_is_rejected_before_provider(self):
        with self.assertRaises(ValueError):
            judge.model_payload('test', {'value': 'x' * judge.MAX_INPUT_BYTES})


if __name__ == '__main__':
    unittest.main()
