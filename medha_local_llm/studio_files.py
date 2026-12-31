"""Bounded in-memory artifact builders. No user-chosen paths or active content."""

from __future__ import annotations

import base64
import io
import textwrap
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

MIMES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain",
    "md": "text/markdown",
    "png": "image/png",
    "py": "text/plain",
    "js": "text/plain",
}


def attachment(ext: str, data: bytes) -> dict[str, str]:
    if ext not in MIMES or not 0 < len(data) <= 3_000_000:
        raise ValueError("Unsupported file type or size.")
    return {"filename": "nivo." + ext, "mime": MIMES[ext], "data": base64.b64encode(data).decode("ascii")}


def pdf(text: str) -> bytes:
    """Write paginated, selectable text with built-in PDF fonts and WinAnsi."""
    # Hex strings keep every user byte outside the PDF operator language.
    lines = []
    for para in text.replace("\r\n", "\n").replace("\r", "\n").expandtabs(4).split("\n"):
        lines.extend(textwrap.wrap(para, 66, replace_whitespace=False, drop_whitespace=False) or [""])
    objects = [
        b"",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    pages = []
    for offset in range(0, len(lines), 39):
        page = len(objects) + 1
        pages.append(f"{page} 0 R")
        commands = [
            "0.13 0.30 0.45 rg 48 783 22 8 re f",
            "0.10 0.16 0.23 rg",
            "BT /F2 15 Tf 79 782 Td (Nivo) Tj ET",
            "0.75 0.80 0.85 RG 48 762 m 547 762 l S",
            "BT /F1 12 Tf 17 TL 48 729 Td",
        ]
        for line in lines[offset : offset + 39]:
            commands.append(f"<{line.encode('cp1252').hex()}> Tj T*")
        commands.extend(["ET", "48 55 m 547 55 l S", f"BT /F2 10 Tf 48 35 Td (Page {len(pages)}) Tj ET"])
        stream = "\n".join(commands).encode("ascii")
        objects.extend(
            [
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {page + 1} 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>".encode(),
                f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
            ]
        )
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(pages)}] /Count {len(pages)} >>".encode()
    data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    entries = ["0000000000 65535 f \n"]
    for i, body in enumerate(objects, 1):
        entries.append(f"{len(data):010} 00000 n \n")
        data.extend(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    start = len(data)
    data.extend(
        f"xref\n0 {len(entries)}\n{''.join(entries)}trailer\n<< /Size {len(entries)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    )
    return bytes(data)


def docx(text: str) -> bytes:
    base = "http://schemas.openxmlformats.org"
    body = "".join(
        '<w:p><w:r><w:t xml:space="preserve">' + escape(line) + "</w:t></w:r></w:p>"
        for line in text.expandtabs(4).splitlines()
    )
    result = io.BytesIO()
    with ZipFile(result, "w", ZIP_DEFLATED) as z:
        z.writestr(
            "[Content_Types].xml",
            f'<Types xmlns="{base}/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        )
        z.writestr(
            "_rels/.rels",
            f'<Relationships xmlns="{base}/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{base}/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        )
        z.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="{base}/wordprocessingml/2006/main"><w:body>{body}<w:sectPr/></w:body></w:document>',
        )
    return result.getvalue()


def document(ext: str, text: str) -> dict[str, str]:
    if (
        not text.strip()
        or len(text) > 4000
        or any((ord(c) < 32 and c not in "\n\t\r") or c in "\ufffe\uffff" or 0xD800 <= ord(c) <= 0xDFFF for c in text)
    ):
        raise ValueError("Use up to 4,000 printable characters.")
    if ext == "pdf":
        try:
            return attachment(ext, pdf(text))
        except UnicodeEncodeError as exc:
            raise ValueError("This PDF font cannot represent that script. Try Word or plain text.") from exc
    if ext == "docx":
        return attachment(ext, docx(text))
    if ext not in {"md", "txt"}:
        raise ValueError("Unsupported document type.")
    return attachment(ext, text.encode("utf-8"))
