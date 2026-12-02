import os
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import app


class ProjectArchiveEditorTests(unittest.TestCase):
    def test_one_request_can_update_multiple_related_source_files(self):
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "project.zip")
            output = os.path.join(folder, "edited.zip")
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("src/main.py", "def main():\n    return 'old'\n")
                archive.writestr("src/ui.js", "const buttonLabel = 'Old';\n")
                archive.writestr("config/settings.cfg", "mode=old\n")
                archive.writestr("assets/icon.bin", bytes([0, 1, 2, 255]))

            model_response = (
                '{"updates":['
                '{"path":"src/main.py","content":"def main():\\n    return \'new\'\\n"},'
                '{"path":"src/ui.js","content":"const buttonLabel = \'New\';\\n"},'
                '{"path":"config/settings.cfg","content":"mode=new\\n"}'
                ']}'
            )
            with patch.object(app, "_call_chat_model", return_value=model_response):
                app._edit_zip_or_apk_file(
                    source,
                    output,
                    "Update the related UI, program logic, and config files consistently",
                    "project.zip",
                )

            with zipfile.ZipFile(output) as archive:
                self.assertIn("return 'new'", archive.read("src/main.py").decode())
                self.assertIn("buttonLabel = 'New'", archive.read("src/ui.js").decode())
                self.assertEqual(archive.read("config/settings.cfg").decode(), "mode=new\n")
                self.assertEqual(archive.read("assets/icon.bin"), bytes([0, 1, 2, 255]))


if __name__ == "__main__":
    unittest.main()
