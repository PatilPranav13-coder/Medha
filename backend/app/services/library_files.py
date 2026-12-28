"""Private project file formats. Only raster uploads are served as images."""
from io import BytesIO
import struct
import zlib
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from fastapi import HTTPException

IMAGE_TYPES = {".png": "image/png", ".jpeg": "image/jpeg", ".jpg": "image/jpeg", ".gif": "image/gif",
               ".webp": "image/webp"}
WORD_TYPES = {".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
              ".doc": "application/msword"}


def _jpeg_size(data: bytes) -> tuple[int, int]:
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 255:
        while pos < len(data) and data[pos] == 255:
            pos += 1
        marker = data[pos]
        pos += 1
        if marker in (0xD9, 0xDA):
            break
        size = int.from_bytes(data[pos:pos + 2], "big")
        if size < 2 or pos + size > len(data):
            break
        if marker in (0xC0, 0xC1, 0xC2) and size >= 8:
            height, width = struct.unpack_from(">HH", data, pos + 3)
            return width, height
        pos += size
    raise ValueError


def _png_size(data: bytes) -> tuple[int, int]:
    if not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"):
        raise ValueError
    width, height = struct.unpack_from(">II", data, 16)
    view = memoryview(data)
    pos = 8
    has_image = False
    while pos + 12 <= len(data):
        size = struct.unpack_from(">I", data, pos)[0]
        end = pos + 8 + size
        if end + 4 > len(data) or zlib.crc32(view[pos+4:end]) != struct.unpack_from(">I", data, end)[0]:
            raise ValueError
        kind = data[pos+4:pos+8]
        if kind == b"IDAT" and size:
            has_image = True
        elif kind == b"IEND":
            if size or end + 4 != len(data) or not has_image:
                raise ValueError
            return width, height
        pos = end + 4
    raise ValueError


def validate_image(extension: str, data: bytes) -> None:
    try:
        if extension == ".png":
            width, height = _png_size(data)
        elif extension in (".jpg", ".jpeg"):
            width, height = _jpeg_size(data)
        elif extension == ".gif" and data[:6] in (b"GIF87a", b"GIF89a") and data.endswith(b";"):
            width, height = struct.unpack_from("<HH", data, 6)
        elif extension == ".webp" and data[:4] == b"RIFF" and data[8:12] == b"WEBP" and int.from_bytes(data[4:8], "little") == len(data) - 8:
            if data[12:16] == b"VP8X" and len(data) >= 30:
                width, height = (1 + int.from_bytes(data[p:p + 3], "little") for p in (24, 27))
            elif data[12:16] == b"VP8L" and data[20] == 47:
                bits = struct.unpack_from("<I", data, 21)[0]
                width, height = 1 + (bits & 16383), 1 + ((bits >> 14) & 16383)
            elif data[12:16] == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
                width, height = (v & 16383 for v in struct.unpack_from("<HH", data, 26))
            else:
                raise ValueError
        else:
            raise ValueError
    except (ValueError, IndexError, struct.error) as exc:
        raise HTTPException(422, "Image data does not match the selected file format.") from exc
    if not width or not height or width * height > 32_000_000:
        raise HTTPException(413, "Images must have positive dimensions and at most 32 million pixels.")


class _WordText(ElementTree.TreeBuilder):
    def doctype(self, *args) -> None:
        raise ValueError("Unsupported document type declaration")


def word_text(extension: str, data: bytes) -> str:
    if extension == ".doc":
        if not data.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
            raise HTTPException(422, "This file does not have a Word binary document header.")
        return ""
    try:
        with ZipFile(BytesIO(data)) as archive:
            if len(archive.infolist()) > 4096 or "[Content_Types].xml" not in archive.namelist():
                raise ValueError
            part = archive.getinfo("word/document.xml")
            if part.file_size > 4_000_000:
                raise HTTPException(413, "The Word text part exceeds the 4 MB preview limit.")
            with archive.open(part) as stream:
                xml = stream.read(4_000_001)
            if len(xml) > 4_000_000:
                raise HTTPException(413, "The Word text part exceeds the 4 MB preview limit.")
        root = ElementTree.fromstring(xml, parser=ElementTree.XMLParser(target=_WordText()))
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        if root.tag != ns + "document":
            raise ValueError
        fragments = []
        for node in root.iter():
            if node.tag == ns + "p":
                fragments.append("\n")
            elif node.tag == ns + "t":
                fragments.append(node.text or "")
        return "".join(fragments).strip()
    except (BadZipFile, KeyError, RuntimeError, ValueError, NotImplementedError, ElementTree.ParseError) as exc:
        raise HTTPException(422, "Nivaru could not read this Word document.") from exc
