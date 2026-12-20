"""Single-page vector drawings for the report, with no installed font dependency.

The figures use bundled TrueType subsets of a Times-compatible serif (regular,
italic and bold) and a monospaced face, with their 1,000-unit metrics. Text is
encoded as WinAnsi; only the characters present in the subsets are accepted.
Coordinates are in points from the top left. No timestamps, compressor
versions, external drawing packages or system fonts enter the output. See
fonts/LICENSE.txt for the font terms.
"""

import json
from pathlib import Path

FONT_DIR = Path(__file__).with_name("fonts")
METRICS = json.loads((FONT_DIR / "metrics.json").read_text(encoding="utf-8"))
STYLES = ("Regular", "Italic", "Bold", "Mono")


def _numbers(*values):
    return " ".join(f"{v:.4f}".rstrip("0").rstrip(".") for v in values)


def _rgb(color):
    return _numbers(*(v / 255 for v in bytes.fromhex(color)))


def _stream(content, font=False):
    size = len(content)
    field = f" /Length1 {size}" if font else ""
    return f"<< /Length {size}{field} >>\nstream\n".encode() + content + b"\nendstream"


def _encode(text, style):
    """WinAnsi bytes for a label, refusing characters the subset lacks."""
    data = str(text).encode("cp1252")
    widths = METRICS[style]["widths"]
    if any(b < 32 or not widths[b - 32] for b in data):
        raise ValueError(f"Label has a character outside the bundled subset: {text!r}")
    return data


def text_width(text, size, style="Regular"):
    """Width in points of a label."""
    widths = METRICS[style]["widths"]
    return sum(widths[b - 32] for b in _encode(text, style)) * size / 1000


def _literal(data):
    out = []
    for b in data:
        if b in b"()\\":
            out.append("\\" + chr(b))
        elif 32 <= b < 127:
            out.append(chr(b))
        else:
            out.append(f"\\{b:03o}")
    return "(" + "".join(out) + ")"


def _unicode_map(codes):
    lines = [f"<{c:02X}> <{ord(bytes([c]).decode('cp1252')):04X}>" for c in sorted(codes)]
    body = "\n".join(lines)
    return ("/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
            "/CMapName /WinAnsiSubset def\n/CMapType 2 def\n"
            "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
            f"{len(lines)} beginbfchar\n{body}\nendbfchar\n"
            "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend").encode("ascii")


def _font(style, number, cmap_ref):
    f = METRICS[style]
    widths = _numbers(*f["widths"])
    box = _numbers(*f["bbox"])
    return [
        (f"<< /Type /Font /Subtype /TrueType /BaseFont /{f['name']} "
         f"/FirstChar 32 /LastChar 255 /Encoding /WinAnsiEncoding "
         f"/Widths [{widths}] /FontDescriptor {number + 1} 0 R /ToUnicode {cmap_ref} 0 R >>").encode(),
        (f"<< /Type /FontDescriptor /FontName /{f['name']} /Flags {f['flags']} /FontBBox [{box}] "
         f"/ItalicAngle {_numbers(f['italic_angle'])} /Ascent {f['ascent']} /Descent {f['descent']} "
         f"/CapHeight {f['cap']} /StemV {f['stemv']} /FontFile2 {number + 2} 0 R >>").encode(),
        _stream((FONT_DIR / (style + ".ttf")).read_bytes(), font=True),
    ]


class Page:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.ops = ["1 J 1 j"]
        self.used = set()
        self.codes = set()

    def _point(self, x, y):
        return _numbers(x, self.h - y)

    def _paint(self, path, fill=None, stroke=None, width=0.6):
        if fill:
            self.ops.append(f"{_rgb(fill)} rg")
        if stroke:
            self.ops.append(f"{_rgb(stroke)} RG {_numbers(width)} w")
        operator = "B" if fill and stroke else "f" if fill else "S"
        self.ops.append(f"{path} {operator}")

    def line(self, x0, y0, x1, y1, color, width=0.6, dash=None):
        if dash:
            self.ops.append(f"[{_numbers(*dash)}] 0 d")
        self._paint(f"{self._point(x0, y0)} m {self._point(x1, y1)} l", stroke=color, width=width)
        if dash:
            self.ops.append("[] 0 d")

    def polyline(self, points, color, width=0.6, dash=None):
        if dash:
            self.ops.append(f"[{_numbers(*dash)}] 0 d")
        first, *rest = points
        path = f"{self._point(*first)} m" + "".join(f" {self._point(*p)} l" for p in rest)
        self._paint(path, stroke=color, width=width)
        if dash:
            self.ops.append("[] 0 d")

    def box(self, x, y, w, h, fill, stroke=None, width=0.6):
        self._paint(f"{self._point(x, y + h)} {_numbers(w, h)} re", fill, stroke, width)

    def polygon(self, vertices, fill, stroke=None, width=0.6):
        first, *rest = vertices
        sides = "".join(f" {self._point(*v)} l" for v in rest)
        self._paint(f"{self._point(*first)} m{sides} h", fill, stroke, width)

    def circle(self, x, y, r, fill, stroke=None, width=0.6):
        k = r * 0.55228475
        p = self._point
        path = (f"{p(x+r, y)} m "
                f"{p(x+r, y+k)} {p(x+k, y+r)} {p(x, y+r)} c "
                f"{p(x-k, y+r)} {p(x-r, y+k)} {p(x-r, y)} c "
                f"{p(x-r, y-k)} {p(x-k, y-r)} {p(x, y-r)} c "
                f"{p(x+k, y-r)} {p(x+r, y-k)} {p(x+r, y)} c h")
        self._paint(path, fill, stroke, width)

    def text(self, x, y, text, size, color, style="Regular", align="left"):
        """Place text by baseline, checking horizontal bounds."""
        data = _encode(text, style)
        w = text_width(text, size, style)
        x -= {"left": 0, "center": w / 2, "right": w}[align]
        if x < -0.01 or x + w > self.w + 0.01:
            raise ValueError(f"Label outside figure: {text!r}")
        self.used.add(style)
        self.codes.update(data)
        self.ops.append(f"{_rgb(color)} rg BT /{style} {_numbers(size)} Tf "
                        f"{self._point(x, y)} Td {_literal(data)} Tj ET")

    def vtext(self, x, y, text, size, color, style="Regular", align="center"):
        """Place text rotated 90 degrees, reading upwards; x is the baseline."""
        data = _encode(text, style)
        h = text_width(text, size, style)
        y += {"left": 0, "center": h / 2, "right": h}[align]
        if y - h < -0.01 or y > self.h + 0.01 or x - size < -0.01:
            raise ValueError(f"Label outside figure: {text!r}")
        self.used.add(style)
        self.codes.update(data)
        self.ops.append(f"{_rgb(color)} rg BT /{style} {_numbers(size)} Tf 0 1 -1 0 "
                        f"{self._point(x, y)} Tm {_literal(data)} Tj ET")

    def save(self, path):
        content = "\n".join(self.ops).encode("ascii")
        styles = [s for s in STYLES if s in self.used]
        objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
                   b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>"]
        fonts = " ".join(f"/{s} {6 + 3 * i} 0 R" for i, s in enumerate(styles))
        objects.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_numbers(self.w)} {_numbers(self.h)}] "
                        f"/Resources << /Font << {fonts} >> >> /Contents 4 0 R >>").encode())
        objects.append(_stream(content))
        objects.append(_stream(_unicode_map(self.codes or {32})))
        for i, s in enumerate(styles):
            objects.extend(_font(s, 6 + 3 * i, 5))
        pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        xref = ["0000000000 65535 f "]
        for i, obj in enumerate(objects, 1):
            xref.append(f"{len(pdf):010} 00000 n ")
            pdf.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
        start = len(pdf)
        pdf.extend(f"xref\n0 {len(xref)}\n".encode())
        pdf.extend("\n".join(xref).encode())
        pdf.extend((f"\ntrailer\n<< /Size {len(xref)} /Root 1 0 R >>"
                    f"\nstartxref\n{start}\n%%EOF\n").encode())
        Path(path).write_bytes(pdf)
