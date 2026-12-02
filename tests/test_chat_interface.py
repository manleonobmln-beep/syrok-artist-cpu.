import os
import unittest

import app


class ChatInterfaceTests(unittest.TestCase):
    def test_chat_page_route_exists(self):
        routes = {route.path: route for route in app.app.routes}
        self.assertIn("/chat", routes)
        self.assertIn("/chat/upload", routes)

    def test_chat_page_asset_exists(self):
        path = os.path.join(os.path.dirname(app.__file__), "chat.html")
        self.assertTrue(os.path.isfile(path))
        with open(path, encoding="utf-8") as handle:
            page = handle.read()
        self.assertIn('type="file" multiple', page)
        self.assertIn("ИИ-модуль", page)

    def test_upload_size_limit_is_explicit(self):
        self.assertEqual(app.CHAT_MAX_FILE_BYTES, 25 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
