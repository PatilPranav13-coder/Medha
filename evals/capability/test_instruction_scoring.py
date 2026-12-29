"""Score the format requested in each instruction without adding hidden rules."""
from __future__ import annotations

import json
import unittest

from evals.capability.bank import load_tasks
from evals.capability.checkers import check_answer, check_constraints


class InstructionScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = {task["id"]: task for task in load_tasks()}

    def test_every_instruction_has_a_passing_format(self) -> None:
        # These examples exercise formatting. Topic relevance still needs a reader.
        examples = {
            "instr-bullets": ["- Record each reading.\n- Check the units.\n- Compare the results.\n"
                              "- Investigate deviations.\n- File the report."],
            "instr-terms": [
                "State each safety assumption. Review the controls.",
                "Explain the test setup. Summarize the findings.",
                "Reproduce the error. Record the result.",
                "Assign an owner. Rehearse the robot demonstration.",
                "Log the rollback procedure. Date the notebook entry.",
                "Add a citation. Verify each satellite check.",
                "List areas of uncertainty. Schedule coding practice.",
                "Set a deadline. Calibrate the sensor.",
                "Check each input. Document the handoff.",
                "Verify the output. Compare the old database.",
            ],
            "instr-words": [
                "Check sensor response against a calibrated reference.",
                "Document project risks before transferring ownership to colleagues.",
                "Back up the production database before running any migration.",
                "Review safety controls and report missing safeguards before operating machinery.",
                "The research summary compares results and notes limitations requiring further study.",
                "Reproduce the bug before changing any code.",
                "Show the robot following a simple marked route.",
                "Record observations promptly with dates in your laboratory notebook.",
                "Check the battery voltage and confirm the satellite antenna deployment.",
                "Schedule daily coding practice and review difficult debugging exercises every Friday.",
            ],
        }
        instructions = [task for task in self.tasks.values() if task["category"] == "instruction_following"]
        self.assertEqual(len(instructions), 40)
        for task in instructions:
            with self.subTest(task=task["id"]):
                group, index = task["id"].rsplit("-", 1)
                constraints = task["constraints"]
                if group == "instr-json":
                    answer = json.dumps(dict.fromkeys(constraints["json_keys"], "sample"))
                elif group == "instr-bullets":
                    answer = "\n".join(examples[group][0].splitlines()[:constraints["bullet_count"]])
                else:
                    answer = examples[group][int(index) - 1]
                self.assertEqual(check_answer(task, answer), (True, ""))

    def test_bullets_are_the_only_nonblank_lines_and_have_content(self) -> None:
        task = self.tasks["instr-bullets-01"]
        for answer in ("Heading\n- Record times.\n- Check units.", "- First\n- Second\nEnd",
                       "- \n- ", "- First\n- ...", "- First\n* Second", "- First. Extra.\n- Second."):
            with self.subTest(answer=answer):
                self.assertFalse(check_answer(task, answer)[0])

    def test_bullets_allow_long_sentences_unless_the_prompt_limits_them(self) -> None:
        text = ("- Note the elapsed time in seconds and the exact temperature of each prepared "
                "sample before starting the next experiment.\n\n- Measure again at 3.5 seconds.")
        self.assertTrue(check_answer(self.tasks["instr-bullets-01"], text)[0])
        self.assertFalse(check_constraints(text, {"bullet_count": 2, "max_words_per_bullet": 18})[0])

    def test_word_count_excludes_punctuation_only_answers(self) -> None:
        task = self.tasks["instr-words-01"]
        self.assertTrue(check_answer(task, "Compare two sensors' readings at 2.5 volts.")[0])
        for answer in ("! ! ! ! ! ! !", "Test the sensor — check the calibration.", "Test voltage."):
            with self.subTest(answer=answer):
                self.assertFalse(check_answer(task, answer)[0])

    def test_requested_words_and_sentence_count(self) -> None:
        task = self.tasks["instr-terms-02"]
        for answer in ("Explain the contest. Review results.", "Test the sample.",
                       "Test the sample! Record results. Repeat.", "Run the test. Obviously, record results."):
            with self.subTest(answer=answer):
                self.assertFalse(check_answer(task, answer)[0])
        self.assertTrue(check_answer(task, "Describe the TEST. Report a 3.5 percent change.")[0])
        self.assertTrue(check_answer(self.tasks["instr-terms-03"],
                                     "Record the result. Consult the secretary.")[0])

    def test_duplicate_json_keys_do_not_disappear_during_parsing(self) -> None:
        task = self.tasks["instr-json-01"]
        self.assertFalse(check_answer(task, r'{"name":"a","purpose":"b","status":"c","\u006eame":"d"}')[0])

    def test_transformation_markers_keep_their_existing_matching_policy(self) -> None:
        self.assertTrue(check_answer(self.tasks["transform-translate-04"],
                                     "Por favor, abre la ventana.")[0])
        self.assertTrue(check_answer(self.tasks["transform-rewrite-04"],
                                     "Repeat the test before making claims.")[0])
        self.assertTrue(check_answer(self.tasks["transform-summary-01"],
                                     "Rubber improved grip in the fieldwork.")[0])
