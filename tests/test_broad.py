"""Tests for the second-turn policies and the string-length bill.

No existing test covers a stored reading on the next turn, or whether a
clarifying question names the divergent answers. tests/test_latent.py covers
classify() on the 12 conformance cases only.
"""

import unittest

from ambiguity_layer.latent.broad_cases import constructed_cases
from ambiguity_layer.latent.decide import classify
from ambiguity_layer.latent.measure import (
    ASK_IF_MANY,
    FORGET,
    RULE,
    STORE,
    clarification_coverage,
    completion_words,
    followup_needed,
    generic_question,
    length_row,
    names_answer,
    question_from_answers,
    question_from_readings,
    separates,
    turn_policy,
)


class BroadSetTests(unittest.TestCase):
    def test_authored_labels_match_the_rule(self) -> None:
        items = constructed_cases()
        self.assertGreaterEqual(len(items), 200)
        counts = {"decision": 0, "latent": 0, "none": 0}
        for item in items:
            counts[item["gold"]] += 1
            predicted = classify(
                item["readings"],
                item["immediate_answers"],
                item["followup_answers"],
            )["label"]
            self.assertEqual(predicted, item["gold"], item["id"])
        self.assertGreaterEqual(counts["latent"], 80)
        self.assertGreaterEqual(counts["decision"], 80)
        self.assertGreaterEqual(counts["none"], 30)

    def test_answer_question_names_the_contrast_and_a_generic_one_does_not(self) -> None:
        answers = ["the riverside path", "the lobby"]
        readings = ["river bank", "financial bank"]
        self.assertTrue(separates(question_from_answers(answers), answers))
        self.assertFalse(separates(question_from_readings(readings), answers))
        self.assertFalse(separates(generic_question(), answers))
        self.assertTrue(names_answer("Which of these did you mean: 2024; 2001?", "2024"))
        self.assertFalse(names_answer("Which one did you mean?", "2024"))

    def test_store_keeps_the_followup_and_asking_every_reading_spends_a_turn(self) -> None:
        item = {
            "readings": ["England and Wales", "Scotland"],
            "immediate_answers": ["every 10 years", "every 10 years"],
            "followup_answers": ["2021", "2022"],
        }
        stored = turn_policy(item, STORE)
        forgotten = turn_policy(item, FORGET)
        asked = turn_policy(item, ASK_IF_MANY)
        rule = turn_policy(item, RULE)
        self.assertEqual(stored["turn2_match"], 1.0)
        self.assertEqual(stored["clarification_turns"], 0)
        self.assertTrue(stored["current_fixed"])
        self.assertEqual(forgotten["turn2_match"], 0.5)
        self.assertEqual(forgotten["clarification_turns"], 0)
        self.assertEqual(asked["clarification_turns"], 1)
        self.assertEqual(rule["clarification_turns"], 0)
        self.assertEqual(rule["turn2_match"], 1.0)

    def test_store_does_not_fix_a_decision_answer(self) -> None:
        item = {
            "readings": ["production location", "story setting"],
            "immediate_answers": ["Toronto", "New York City"],
            "followup_answers": ["Canada", "the United States"],
        }
        stored = turn_policy(item, STORE)
        rule = turn_policy(item, RULE)
        self.assertFalse(stored["current_fixed"])
        self.assertEqual(stored["clarification_turns"], 0)
        self.assertTrue(rule["current_fixed"])
        self.assertEqual(rule["clarification_turns"], 1)

    def test_two_stage_keeps_followups_only_when_the_immediate_answers_match(self) -> None:
        decision = {
            "question": "When?",
            "readings": ["a", "b"],
            "immediate_answers": ["2024", "2001"],
            "followup": "Who won?",
            "followup_answers": ["Dodgers", "Diamondbacks"],
        }
        latent = {
            "question": "How often?",
            "readings": ["England", "Scotland"],
            "immediate_answers": ["every 10 years", "every 10 years"],
            "followup": "When was the last one?",
            "followup_answers": ["2021", "2022"],
        }
        self.assertFalse(followup_needed(decision["readings"], decision["immediate_answers"]))
        self.assertTrue(followup_needed(latent["readings"], latent["immediate_answers"]))
        self.assertLess(
            completion_words(decision, followups=False),
            completion_words(decision, followups=True),
        )
        staged = length_row([decision, latent], mode="two_stage")
        full = length_row([decision, latent], mode="full")
        self.assertLess(staged["completion_words"], full["completion_words"])
        self.assertEqual(staged["calls"], 3)

    def test_constructed_decision_questions_name_their_answers(self) -> None:
        coverage = clarification_coverage(constructed_cases())
        self.assertEqual(coverage["answer_list_rate"], 1.0)
        self.assertLess(coverage["reading_list_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
