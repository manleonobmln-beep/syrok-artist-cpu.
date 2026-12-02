import os
import unittest

import app


class ArtistGeneratorUiTests(unittest.TestCase):
    def test_home_route_serves_generator_page(self):
        routes = {route.path: route for route in app.app.routes}
        self.assertIn("/", routes)
        self.assertEqual(routes["/"].endpoint.__name__, "artist_home")
        page_path = os.path.join(os.path.dirname(app.__file__), "artist.html")
        self.assertTrue(os.path.isfile(page_path))
        with open(page_path, encoding="utf-8") as handle:
            page = handle.read()
        self.assertIn("/artist/generate-async", page)
        self.assertIn("/artist/jobs/", page)
        self.assertIn("Сгенерировать", page)
        self.assertIn('id="preview"', page)
        self.assertIn('id="download"', page)
        self.assertIn('id="token"', page)


if __name__ == "__main__":
    unittest.main()
