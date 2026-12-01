import os
import tempfile
import unittest

TEMP_DIR = tempfile.TemporaryDirectory()
os.environ["ARTIST_CHARACTER_DB"] = os.path.join(TEMP_DIR.name, "characters.sqlite3")

from character_memory import delete_character, get_character, list_characters, save_character


class CharacterMemoryTests(unittest.TestCase):
    def test_create_and_read(self):
        item = save_character("Mira", "Silver hair, blue coat, amber eyes.")
        self.assertEqual(item["name"], "Mira")
        self.assertEqual(get_character(item["id"])["description"], "Silver hair, blue coat, amber eyes.")

    def test_update_keeps_id(self):
        item = save_character("Mira", "Silver hair, blue coat, amber eyes.")
        changed = save_character("Mira V2", "Silver hair, black coat, amber eyes.", item["id"])
        self.assertEqual(changed["id"], item["id"])
        self.assertEqual(changed["name"], "Mira V2")

    def test_delete(self):
        item = save_character("Mira", "Silver hair, blue coat, amber eyes.")
        self.assertTrue(delete_character(item["id"]))
        self.assertIsNone(get_character(item["id"]))

    def test_list(self):
        save_character("Mira", "Silver hair, blue coat, amber eyes.")
        self.assertGreaterEqual(len(list_characters()), 1)


if __name__ == "__main__":
    unittest.main()
