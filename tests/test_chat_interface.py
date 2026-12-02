import os
import unittest

import app


class ChatInterfaceTests(unittest.TestCase):
    def test_chat_page_route_exists(self):
        routes = {route.path: route for route in app.app.routes}
        self.assertIn("/chat", routes)
        self.assertIn("/chat/upload", routes)
        self.assertIn("/chat/message", routes)
        self.assertIn("/chat/download/{attachment_id}", routes)

    def test_chat_page_asset_exists(self):
        path = os.path.join(os.path.dirname(app.__file__), "chat.html")
        self.assertTrue(os.path.isfile(path))
        with open(path, encoding="utf-8") as handle:
            page = handle.read()
        self.assertIn('type="file" multiple', page)
        self.assertIn("ИИ-провайдер", page)
        self.assertIn("/chat/message", page)
        self.assertIn("attachment_ids", page)

    def test_upload_size_limit_is_explicit(self):
        self.assertEqual(app.CHAT_MAX_FILE_BYTES, 25 * 1024 * 1024)
        self.assertIn(".py", app.CHAT_TEXT_EXTENSIONS)
        self.assertIn(".json", app.CHAT_TEXT_EXTENSIONS)
        self.assertEqual(app.CHAT_DOCX_EXTENSION, ".docx")
        self.assertEqual(app.CHAT_XLSX_EXTENSION, ".xlsx")
        self.assertEqual(app.CHAT_PPTX_EXTENSION, ".pptx")


if __name__ == "__main__":
    unittest.main()
