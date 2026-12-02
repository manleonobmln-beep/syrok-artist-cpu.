import threading
import unittest
from unittest.mock import patch

import app


class CharacterSequenceTests(unittest.TestCase):
    def setUp(self):
        with app.jobs_lock:
            app.jobs.clear()
        if app.generation_lock.locked():
            self.fail("generation lock unexpectedly held before test")

    def test_sequence_creates_all_frames_with_saved_profile_and_seed(self):
        parent_id = app.new_job("character_sequence")
        body = app.SequenceRequest(
            character_id="char-1",
            actions=["turn left", "raise a hand", "walk forward"],
            seed=12345,
            steps=10,
        )
        character = {
            "id": "char-1",
            "name": "Mira",
            "description": "Silver hair, blue coat, amber eyes.",
        }
        result = {
            "data": b"image-bytes",
            "mime_type": "image/png",
            "width": 512,
            "height": 512,
            "seed": 12345,
            "steps_requested": 10,
            "steps_used": 10,
            "prompt_used": "",
            "prompt_info": {},
            "validation": {"passed": True},
            "seconds": 1.0,
        }

        with patch.object(app, "generate_image", return_value=result) as generate:
            app.run_sequence_job(parent_id, body, character)

        parent = app.jobs[parent_id]
        self.assertEqual(parent["status"], "sequence_completed")
        self.assertEqual(parent["frame_count"], 3)
        self.assertFalse(parent["identity_guaranteed"])
        self.assertEqual(len(parent["frame_job_ids"]), 3)
        self.assertEqual(generate.call_count, 3)

        prompts = [call.args[0].prompt for call in generate.call_args_list]
        self.assertTrue(all("Silver hair, blue coat, amber eyes." in p for p in prompts))
        self.assertIn("turn left", prompts[0])
        self.assertIn("raise a hand", prompts[1])
        self.assertIn("walk forward", prompts[2])
        self.assertTrue(all(call.args[0].seed == 12345 for call in generate.call_args_list))
        self.assertTrue(all(call.args[0].steps == 10 for call in generate.call_args_list))
        self.assertTrue(all(app.jobs[job_id]["status"] == "completed" for job_id in parent["frame_job_ids"]))
        self.assertFalse(app.generation_lock.locked())

    def test_sequence_marks_failure_and_releases_lock(self):
        parent_id = app.new_job("character_sequence")
        body = app.SequenceRequest(
            character_id="char-1",
            actions=["turn left", "walk forward"],
        )
        character = {
            "id": "char-1",
            "name": "Mira",
            "description": "Silver hair, blue coat, amber eyes.",
        }

        with patch.object(app, "generate_image", side_effect=RuntimeError("test generation failure")):
            app.run_sequence_job(parent_id, body, character)

        self.assertEqual(app.jobs[parent_id]["status"], "failed")
        self.assertIn("test generation failure", app.jobs[parent_id]["error"])
        self.assertFalse(app.generation_lock.locked())


if __name__ == "__main__":
    unittest.main()
