import os
import tempfile
import unittest
from unittest.mock import patch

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


    def test_pptx_editor_changes_text_and_keeps_presentation(self):
        from pptx import Presentation
        from pptx.util import Inches

        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "source.pptx")
            output = os.path.join(folder, "edited.pptx")
            presentation = Presentation()
            slide = presentation.slides.add_slide(presentation.slide_layouts[6])
            shape = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(5), Inches(1))
            shape.text = "Old title"
            presentation.save(source)

            with patch.object(app, "_call_chat_model", return_value="[0] New title"):
                app._edit_pptx_file(source, output, "Change title", "source.pptx")

            edited = Presentation(output)
            self.assertEqual(edited.slides[0].shapes[0].text, "New title")


    def test_pdf_editor_rebuilds_extractable_text_pdf(self):
        from reportlab.pdfgen import canvas

        font_candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        ]
        if not any(os.path.isfile(path) for path in font_candidates):
            self.skipTest("No Unicode font installed for PDF generation")
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "source.pdf")
            output = os.path.join(folder, "edited.pdf")
            pdf = canvas.Canvas(source)
            pdf.drawString(72, 720, "Old PDF text")
            pdf.save()

            with patch.object(app, "_call_chat_model", return_value="[PAGE 1]\\nNew PDF text"):
                app._edit_pdf_file(source, output, "Change the text", "source.pdf")

            from pypdf import PdfReader
            self.assertIn("New PDF text", PdfReader(output).pages[0].extract_text())

    def test_upload_size_limit_is_explicit(self):
        self.assertEqual(app.CHAT_MAX_FILE_BYTES, 25 * 1024 * 1024)
        self.assertIn(".py", app.CHAT_TEXT_EXTENSIONS)
        self.assertIn(".json", app.CHAT_TEXT_EXTENSIONS)
        self.assertEqual(app.CHAT_DOCX_EXTENSION, ".docx")
        self.assertEqual(app.CHAT_XLSX_EXTENSION, ".xlsx")
        self.assertEqual(app.CHAT_PPTX_EXTENSION, ".pptx")
        self.assertEqual(app.CHAT_PDF_EXTENSION, ".pdf")


if __name__ == "__main__":
    unittest.main()
