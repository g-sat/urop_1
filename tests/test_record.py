"""Tests for the reading record that is edited before the next prompt.

No existing test checks that a rejected reading is absent from the next input.
tests/test_latent.py covers the label. tests/test_broad.py covers turn counts
on lists that are not deleted from a prompt.
"""

import unittest

from ambiguity_layer.latent.record import (
    ASK_REBUILD,
    DELETE,
    FORGET_PROMPT,
    STORE,
    build_prompt,
    chosen_index,
    contains_span,
    score_reply,
    select_message,
    usable_latent,
)


CENSUS = {
    "question": "How often is a census taken in the UK?",
    "readings": ["England and Wales", "Scotland"],
    "immediate_answers": ["every 10 years", "every 10 years"],
    "followup": "When was the most recent census?",
    "followup_answers": ["2021", "2022"],
}


class ReadingRecordTests(unittest.TestCase):
    def test_second_message_can_name_either_reading(self) -> None:
        self.assertTrue(usable_latent(CENSUS))
        followup = CENSUS["followup"]
        readings = CENSUS["readings"]
        self.assertEqual(chosen_index(select_message(readings[1], followup), readings), 1)
        self.assertEqual(chosen_index(select_message(readings[0], followup), readings), 0)

    def test_longest_reading_wins_when_one_contains_the_other(self) -> None:
        readings = ["cup", "world cup"]
        message = select_message("world cup", "Which year?")
        self.assertEqual(chosen_index(message, readings), 1)

    def test_rejection_removes_the_first_reading_only_from_delete_and_ask(self) -> None:
        built = {
            policy: build_prompt(CENSUS, policy, chosen=1)
            for policy in (STORE, FORGET_PROMPT, DELETE, ASK_REBUILD)
        }
        self.assertTrue(built[STORE]["rejected_in_prompt"])
        self.assertTrue(built[FORGET_PROMPT]["rejected_in_prompt"])
        self.assertIn("Ignore and forget", built[FORGET_PROMPT]["prompt"])
        self.assertFalse(built[DELETE]["rejected_in_prompt"])
        self.assertFalse(built[ASK_REBUILD]["rejected_in_prompt"])
        self.assertEqual(built[DELETE]["clarification_turns"], 0)
        self.assertEqual(built[ASK_REBUILD]["clarification_turns"], 1)
        self.assertNotIn("I mean", built[DELETE]["prompt"])
        self.assertFalse(built[STORE]["chosen_in_prompt"])
        self.assertFalse(built[FORGET_PROMPT]["chosen_in_prompt"])
        self.assertTrue(built[DELETE]["chosen_in_prompt"])
        self.assertTrue(built[ASK_REBUILD]["chosen_in_prompt"])
        for row in built.values():
            self.assertNotIn("2021", row["prompt"])
            self.assertNotIn("2022", row["prompt"])

    def test_confirming_the_first_reading_does_not_pull_the_other_one_back(self) -> None:
        row = build_prompt(CENSUS, DELETE, chosen=0)
        self.assertTrue(contains_span(row["prompt"], "England and Wales"))
        self.assertFalse(contains_span(row["prompt"], "Scotland"))

    def test_a_reply_is_contaminated_when_it_names_the_rejected_reading(self) -> None:
        clean = score_reply("2022", "Scotland", ["England and Wales"], "2022")
        dirty = score_reply(
            "2021, for England and Wales",
            "Scotland",
            ["England and Wales"],
            "2022",
        )
        self.assertFalse(clean["contaminated"])
        self.assertTrue(clean["matches_chosen_answer"])
        self.assertFalse(clean["matches_rejected_answer"])
        self.assertTrue(dirty["contaminated"])
        self.assertFalse(dirty["matches_chosen_answer"])
        self.assertTrue(
            score_reply("2021", "Scotland", ["England and Wales"], "2022", ["2021"])[
                "matches_rejected_answer"
            ]
        )

    def test_a_question_that_already_names_a_reading_is_not_usable(self) -> None:
        named = dict(CENSUS)
        named["question"] = "How often is a census taken in Scotland?"
        self.assertFalse(usable_latent(named))

    def test_shared_answer_that_names_a_reading_is_not_usable(self) -> None:
        leaked = dict(CENSUS)
        leaked["immediate_answers"] = [
            "England and Wales, every 10 years",
            "England and Wales, every 10 years",
        ]
        self.assertFalse(usable_latent(leaked))


if __name__ == "__main__":
    unittest.main()
