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
        self.assertEqual(routes["/chat/message"].endpoint.__name__, "edit_chat_files")

    def test_chat_page_asset_exists(self):
        path = os.path.join(os.path.dirname(app.__file__), "chat.html")
        self.assertTrue(os.path.isfile(path))
        with open(path, encoding="utf-8") as handle:
            page = handle.read()
        self.assertIn('type="file" multiple', page)
        self.assertIn("ИИ-провайдер", page)
        self.assertIn("/chat/message", page)
        self.assertIn("attachment_ids", page)
        self.assertIn("Убрать файл", page)
        self.assertIn("selected.splice(i,1)", page)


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

            with patch.object(app, "_call_chat_model", return_value="[PAGE 1]\nNew PDF text"):
                app._edit_pdf_file(source, output, "Change the text", "source.pdf")

            from pypdf import PdfReader
            self.assertIn("New PDF text", PdfReader(output).pages[0].extract_text())


    def test_zip_editor_changes_text_and_keeps_binary_entries(self):
        import zipfile

        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "source.zip")
            output = os.path.join(folder, "edited.zip")
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("docs/readme.txt", "Old text")
                archive.writestr("assets/blob.bin", b"\\x00\\x01\\x02")
            response = '{"updates":[{"path":"docs/readme.txt","content":"New text"}]}'
            with patch.object(app, "_call_chat_model", return_value=response):
                app._edit_zip_or_apk_file(source, output, "Change readme", "source.zip")
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(archive.read("docs/readme.txt").decode(), "New text")
                self.assertEqual(archive.read("assets/blob.bin"), b"\\x00\\x01\\x02")

    def test_apk_editor_removes_invalidated_signature_files(self):
        import zipfile

        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "source.apk")
            output = os.path.join(folder, "edited.apk")
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("assets/settings.txt", "old")
                archive.writestr("META-INF/CERT.SF", "signature")
                archive.writestr("META-INF/CERT.RSA", b"signature")
                archive.writestr("classes.dex", b"\\x00dex")
            response = '{"updates":[{"path":"assets/settings.txt","content":"new"}]}'
            with patch.object(app, "_call_chat_model", return_value=response):
                app._edit_zip_or_apk_file(source, output, "Change setting", "source.apk", is_apk=True)
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(archive.read("assets/settings.txt").decode(), "new")
                self.assertIn("classes.dex", archive.namelist())
                self.assertFalse(any(name.startswith("META-INF/") for name in archive.namelist()))


    def test_zip_editor_rejects_path_traversal(self):
        import zipfile
        from fastapi import HTTPException

        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "unsafe.zip")
            output = os.path.join(folder, "edited.zip")
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("../outside.txt", "unsafe")
            with self.assertRaises(HTTPException) as raised:
                app._edit_zip_or_apk_file(source, output, "Edit", "unsafe.zip")
            self.assertEqual(raised.exception.status_code, 415)


    def test_clumsy_preset_validator_accepts_comments_and_named_filters(self):
        content = "# common presets\nDNS: udp.DstPort == 53\nHTTPS: tcp.DstPort == 443\n"
        self.assertEqual(app._validate_clumsy_preset_file(content, "config.txt"), content)

    def test_clumsy_preset_validator_rejects_malformed_and_duplicate_lines(self):
        from fastapi import HTTPException

        for content in ("missing separator\n", "empty filter: \n", "DNS: udp\n dns: tcp\n"):
            with self.subTest(content=content):
                with self.assertRaises(HTTPException):
                    app._validate_clumsy_preset_file(content, "config.txt")

    def test_clumsy_preset_validator_enforces_64_presets(self):
        from fastapi import HTTPException

        content = "".join(f"Preset {index}: udp\n" for index in range(65))
        with self.assertRaises(HTTPException):
            app._validate_clumsy_preset_file(content, "config.txt")

    def test_upload_size_limit_is_explicit(self):
        self.assertEqual(app.CHAT_MAX_FILE_BYTES, 25 * 1024 * 1024)
        self.assertIn(".py", app.CHAT_TEXT_EXTENSIONS)
        self.assertIn(".json", app.CHAT_TEXT_EXTENSIONS)
        self.assertEqual(app.CHAT_DOCX_EXTENSION, ".docx")
        self.assertEqual(app.CHAT_XLSX_EXTENSION, ".xlsx")
        self.assertEqual(app.CHAT_PPTX_EXTENSION, ".pptx")
        self.assertEqual(app.CHAT_PDF_EXTENSION, ".pdf")
        self.assertEqual(app.CHAT_ZIP_EXTENSION, ".zip")
        self.assertEqual(app.CHAT_APK_EXTENSION, ".apk")
        self.assertEqual(app.CHAT_RAR_EXTENSION, ".rar")


if __name__ == "__main__":
    unittest.main()
