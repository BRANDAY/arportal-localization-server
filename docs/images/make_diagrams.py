"""Draw the README pictures: the overview and the C4 diagrams (levels 1-3).

    uv run python docs/images/make_diagrams.py

Writes the SVG sources next to this file and, if Microsoft Edge is installed, a PNG of each
(rendered at twice the size). Edit the texts and coordinates below and run it again.
"""
from __future__ import annotations

import html
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FONT = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

# C4 colours (the usual ones from the C4 model's examples)
PERSON = "#08427b"
SYSTEM = "#1168bd"
CONTAINER = "#438dd5"
COMPONENT = "#85bbf0"
EXTERNAL = "#8a8a8a"
STORE = "#438dd5"
LINE = "#5f6b7a"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def wrap(text: str, width: float, size: float, factor: float = 0.53) -> list[str]:
    """Greedy word wrap by an estimate of the average glyph width."""
    max_chars = max(4, int(width / (size * factor)))
    out, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > max_chars:
            out.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        out.append(cur)
    return out


class Svg:
    def __init__(self, w: int, h: int, bg: str = "#ffffff", border: bool = True):
        self.w, self.h = w, h
        self.parts: list[str] = []
        self.defs = f"""<defs>
  <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" orient="auto-start-reverse">
    <path d="M0 0L10 5L0 10Z" fill="{LINE}"/></marker>
  <marker id="arrT" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M0 0L10 5L0 10Z" fill="#5eead4"/></marker>
  <marker id="arrA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M0 0L10 5L0 10Z" fill="#fbbf24"/></marker>
  <filter id="sh" x="-10%" y="-10%" width="120%" height="130%">
    <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0b1220" flood-opacity="0.18"/></filter>
</defs>"""
        if border:
            self.add(f'<rect x="0.5" y="0.5" width="{w-1}" height="{h-1}" rx="18" fill="{bg}" stroke="#d6dde6"/>')
        else:
            self.add(f'<rect width="{w}" height="{h}" fill="{bg}"/>')

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=15, fill="#1f2937", weight=400, anchor="start", opacity=1.0, italic=False):
        style = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
                 f'text-anchor="{anchor}" opacity="{opacity}"{style}>{esc(s)}</text>')

    def block(self, cx, cy, name, kind, desc, w, fg="#ffffff", name_size=17, desc_size=14):
        """Name, [kind], description, centred on (cx, cy)."""
        lines = [(name, name_size, 700, 1.0)]
        lines += [(k, 13, 400, 0.85) for k in wrap(kind, w, 13)]
        d = wrap(desc, w, desc_size) if desc else []
        heights = [name_size * 1.3] + [13 * 1.35] * (len(lines) - 1) + ([6] if d else []) + [desc_size * 1.35] * len(d)
        y = cy - sum(heights) / 2 + name_size
        for i, (s, size, wt, op) in enumerate(lines):
            self.text(cx, y, s, size, fg, wt, "middle", op)
            y += 13 * 1.35 if i < len(lines) - 1 else 0
            if i == 0:
                y += 0  # spacing handled by next line height
        y += 6 + desc_size * 1.35 if d else 0
        for s in d:
            self.text(cx, y, s, desc_size, fg, 400, "middle", 0.95)
            y += desc_size * 1.35

    def box(self, x, y, w, h, name, kind, desc, fill, fg="#ffffff", dashed=False, rx=12):
        dash = ' stroke-dasharray="7 5"' if dashed else ""
        stroke = "#5f6b7a" if dashed else fill
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="1.5"{dash} filter="url(#sh)"/>')
        self.block(x + w / 2, y + h / 2, name, kind, desc, w - 28, fg)

    def person(self, cx, top, w, h, name, kind, desc, fill=PERSON):
        r = 27
        self.add(f'<circle cx="{cx}" cy="{top + r}" r="{r}" fill="{fill}" filter="url(#sh)"/>')
        self.add(f'<rect x="{cx - w / 2}" y="{top + 2 * r - 4}" width="{w}" height="{h}" rx="26" fill="{fill}" filter="url(#sh)"/>')
        self.block(cx, top + 2 * r - 4 + h / 2, name, kind, desc, w - 32)

    def store(self, x, y, w, h, name, kind, desc, fill=STORE, fg="#ffffff"):
        e = 12
        self.add(f'<path d="M{x} {y + e}V{y + h - e}A{w / 2} {e} 0 0 0 {x + w} {y + h - e}V{y + e}" fill="{fill}" filter="url(#sh)"/>')
        self.add(f'<ellipse cx="{x + w / 2}" cy="{y + e}" rx="{w / 2}" ry="{e}" fill="{fill}"/>')
        self.add(f'<ellipse cx="{x + w / 2}" cy="{y + e}" rx="{w / 2}" ry="{e}" fill="none" stroke="#ffffff" stroke-opacity="0.55"/>')
        self.block(x + w / 2, y + h / 2 + 6, name, kind, desc, w - 28, fg)

    def boundary(self, x, y, w, h, name, kind):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#f5f8fc" stroke="#7a8796" '
                 f'stroke-width="1.5" stroke-dasharray="9 6"/>')
        self.text(x + 18, y + h - 34, name, 16, "#334155", 700)
        self.text(x + 18, y + h - 15, kind, 13, "#475569")

    def arrow(self, pts, label="", tech="", lx=None, ly=None, anchor="middle", dashed=False, width=230, marker="arr",
              color=LINE, label_color="#334155", bg=False):
        d = "M" + "L".join(f"{px} {py}" for px, py in pts)
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"{dash} marker-end="url(#{marker})"/>')
        if label:
            if lx is None:
                (ax, ay), (bx, by) = pts[len(pts) // 2 - 1], pts[len(pts) // 2]
                lx, ly = (ax + bx) / 2, (ay + by) / 2 - 8
            y = ly
            lines = wrap(label, width, 13.5)
            if bg:
                n = len(lines) + (len(wrap(f"[{tech}]", width, 12.5)) if tech else 0)
                longest = max([len(x) for x in lines] + ([len(tech) + 2] if tech else [])) * 13.5 * 0.55
                bx = lx - longest / 2 if anchor == "middle" else (lx if anchor == "start" else lx - longest)
                self.add(f'<rect x="{bx - 6}" y="{ly - 14}" width="{longest + 12}" height="{n * 17 + 4}" rx="4" fill="#ffffff"/>')
            for s in lines:
                self.text(lx, y, s, 13.5, label_color, 600, anchor)
                y += 17
            if tech:
                for s in wrap(f"[{tech}]", width, 12.5):
                    self.text(lx, y, s, 12.5, "#64748b", 400, anchor)
                    y += 16

    def legend(self, x, y, items):
        for fill, label, shape in items:
            if shape == "person":
                self.add(f'<circle cx="{x + 9}" cy="{y - 5}" r="8" fill="{fill}"/>')
            elif shape == "dashed":
                self.add(f'<rect x="{x}" y="{y - 13}" width="18" height="16" rx="4" fill="none" stroke="#5f6b7a" stroke-dasharray="4 3"/>')
            else:
                self.add(f'<rect x="{x}" y="{y - 13}" width="18" height="16" rx="4" fill="{fill}"/>')
            self.text(x + 26, y, label, 13, "#475569")
            x += 34 + len(label) * 6.9

    def save(self, name: str) -> Path:
        body = "\n".join(self.parts)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
               f'height="{self.h}" font-family="{FONT}">\n{self.defs}\n{body}\n</svg>\n')
        p = HERE / f"{name}.svg"
        p.write_text(svg, encoding="utf-8", newline="\n")
        return p


# ---------------------------------------------------------------- overview (what the server does)

def overview() -> Path:
    s = Svg(1280, 600, bg="#0b1220", border=False)
    s.add('<rect width="1280" height="600" fill="#0e1628"/>')
    s.text(56, 66, "AR PORTAL · LOCALISATION SERVER", 15, "#5eead4", 600)
    s.text(56, 112, "The room is the marker", 38, "#f8fafc", 700)
    s.text(56, 146, "Scan a room once. Afterwards any phone is recognised in it within seconds, and the app puts the door", 17, "#cbd5e1")
    s.text(56, 170, "back where it was - self-hosted on a PC in the same Wi-Fi, without markers, QR codes, GPS or a cloud.", 17, "#cbd5e1")

    cards = [(56, "1", "Scan once", "A staff member walks round the room with the app for 1-2 minutes: video plus the phone's ARCore pose for every frame."),
             (462, "2", "Build the map", "The server builds a metric 3D map of the room, its plan with walls and doorways, and keeps the door the staff member placed."),
             (868, "3", "Find the room, place the door", "A visitor's phone sends a 1-2 s clip. The server recognises the room and answers where the door is in that phone's AR world.")]
    for x, num, title, desc in cards:
        s.add(f'<rect x="{x}" y="210" width="356" height="350" rx="20" fill="#131d33" stroke="#24324d"/>')
        s.add(f'<circle cx="{x + 34}" cy="244" r="15" fill="none" stroke="#2dd4bf" stroke-width="2"/>')
        s.text(x + 34, 250, num, 16, "#5eead4", 700, "middle")
        s.text(x + 60, 251, title, 20, "#f1f5f9", 700)
        y = 486
        for line in wrap(desc, 316, 15):
            s.text(x + 22, y, line, 15, "#b6c2d4")
            y += 21

    # 1: top-down room with the walk and a phone
    x0, y0 = 56 + 58, 282
    s.add(f'<rect x="{x0}" y="{y0}" width="240" height="160" rx="6" fill="#0e1628" stroke="#94a3b8" stroke-width="3"/>')
    s.add(f'<path d="M{x0 + 150} {y0 + 160}h52" stroke="#fbbf24" stroke-width="6"/>')
    s.add(f'<rect x="{x0 + 20}" y="{y0 + 20}" width="60" height="36" rx="4" fill="#1e293b" stroke="#475569"/>')
    s.add(f'<rect x="{x0 + 170}" y="{y0 + 18}" width="50" height="50" rx="25" fill="#1e293b" stroke="#475569"/>')
    s.add(f'<path d="M{x0 + 40} {y0 + 120}C{x0 + 60} {y0 + 80} {x0 + 110} {y0 + 70} {x0 + 140} {y0 + 90}S{x0 + 200} {y0 + 140} {x0 + 214} {y0 + 110}" '
          f'fill="none" stroke="#5eead4" stroke-width="3" stroke-dasharray="2 9" stroke-linecap="round"/>')
    s.add(f'<g transform="rotate(-20 {x0 + 214} {y0 + 104})"><rect x="{x0 + 205}" y="{y0 + 88}" width="18" height="32" rx="4" fill="#e2e8f0"/>'
          f'<rect x="{x0 + 208}" y="{y0 + 92}" width="12" height="22" rx="2" fill="#2dd4bf"/></g>')
    s.text(x0 + 176, y0 + 186, "door", 12, "#fbbf24", 600, "middle")

    # 2: PC with a point cloud and the plan
    x1 = 462 + 48
    s.add(f'<rect x="{x1}" y="282" width="260" height="160" rx="10" fill="#0b1220" stroke="#64748b" stroke-width="3"/>')
    s.add(f'<path d="M{x1 + 110} 442h40l8 22h-56z" fill="#475569"/><rect x="{x1 + 80}" y="462" width="100" height="6" rx="3" fill="#475569"/>')
    import random
    rnd = random.Random(7)
    pts = []
    for _ in range(140):
        side = rnd.choice(["top", "left", "right"])
        if side == "top":
            px, py = x1 + 30 + rnd.random() * 200, 300 + rnd.random() * 8
        elif side == "left":
            px, py = x1 + 30 + rnd.random() * 8, 300 + rnd.random() * 120
        else:
            px, py = x1 + 222 + rnd.random() * 8, 300 + rnd.random() * 120
        pts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.6" fill="#5eead4" opacity="{0.45 + rnd.random() * 0.5:.2f}"/>')
    s.add("".join(pts))
    s.add(f'<path d="M{x1 + 34} 424V304H{x1 + 226}V424" fill="none" stroke="#f97316" stroke-width="2.5"/>')
    s.add(f'<path d="M{x1 + 120} 424h44" stroke="#f8fafc" stroke-width="2.5"/>')
    s.add(f'<rect x="{x1 + 124}" y="392" width="36" height="32" fill="none" stroke="#fbbf24" stroke-width="2.5"/>')
    s.text(x1 + 130, 360, "3D map + plan", 13, "#e2e8f0", 600, "middle")

    # 3: phone with the door and the request / answer
    x2 = 868 + 40
    s.add(f'<rect x="{x2}" y="276" width="104" height="186" rx="16" fill="#0f172a" stroke="#475569" stroke-width="3"/>')
    s.add(f'<rect x="{x2 + 8}" y="286" width="88" height="166" rx="10" fill="#cfc3ad"/>')
    s.add(f'<path d="M{x2 + 30} 430V352A22 22 0 0 1 {x2 + 74} 352V430Z" fill="#e9b872" stroke="#2dd4bf" stroke-width="3"/>')
    s.add(f'<rect x="{x2 + 8}" y="430" width="88" height="22" fill="#857866"/>')
    s.add(f'<rect x="{x2 + 196}" y="300" width="96" height="70" rx="8" fill="#0b1220" stroke="#64748b" stroke-width="2.5"/>')
    s.text(x2 + 244, 340, "server", 13, "#e2e8f0", 600, "middle")
    s.arrow([(x2 + 112, 318), (x2 + 188, 318)], marker="arrT", color="#5eead4")
    s.text(x2 + 150, 306, "clip + AR pose", 12, "#5eead4", 600, "middle")
    s.arrow([(x2 + 188, 360), (x2 + 112, 360)], marker="arrA", color="#fbbf24")
    s.text(x2 + 150, 384, "room + door", 12, "#fbbf24", 600, "middle")
    s.text(x2 + 244, 420, "1-5 s", 22, "#f8fafc", 700, "middle")
    s.text(x2 + 244, 440, "per answer", 12, "#94a3b8", 400, "middle")
    return s.save("overview")


# ---------------------------------------------------------------- C4 level 1: system context

def context() -> Path:
    s = Svg(1200, 660)
    s.text(36, 48, "Level 1 · System context", 22, "#0f172a", 700)
    s.text(36, 74, "Who uses the localisation server and what it talks to.", 15, "#475569")
    s.person(170, 110, 250, 132, "Staff member", "[Person]", "Scans a room once, places the door, starts the server.")
    s.person(170, 380, 250, 132, "Visitor", "[Person]", "Opens the app and walks through the doorway into VR and back.")
    s.box(450, 270, 270, 170, "AR Portal app", "[Software System: Android, React Native, ViroReact, ARCore]",
          "Records the room, shows the door in AR, the portal into VR.", EXTERNAL)
    s.box(880, 250, 280, 210, "Localisation server", "[Software System: Python, FastAPI]",
          "Builds a 3D map of a room from a recording. Recognises the room from a short clip and says where the door is.",
          SYSTEM)
    s.box(450, 510, 270, 120, "ReactVision Advanced VPS", "[Software System, external, optional]",
          "A second way to find the room. Prepared, never run.", "#ffffff", fg="#475569", dashed=True)
    s.arrow([(295, 250), (450, 312)], "Scans the room, places the door", lx=372, ly=242, width=170)
    s.arrow([(295, 470), (450, 400)], "Looks through the phone", lx=372, ly=470, width=150)
    s.arrow([(720, 410), (880, 410)], "Uploads recordings; sends a clip, gets the room and the door",
            "HTTP/JSON on the local Wi-Fi", lx=800, ly=300, width=150)
    s.arrow([(295, 165), (1020, 165), (1020, 250)], "Starts it, watches builds and requests in the monitoring panel",
            "desktop window on the server PC", lx=660, ly=130, width=600)
    s.arrow([(585, 440), (585, 510)], "Finds the room (optional)", "HTTPS", lx=600, ly=470, anchor="start", dashed=True,
            width=200)
    s.legend(760, 636, [(PERSON, "Person", "person"), (SYSTEM, "System in scope", "rect"),
                        (EXTERNAL, "Other system", "rect"), ("", "Optional", "dashed")])
    return s.save("c4-context")


# ---------------------------------------------------------------- C4 level 2: containers

def containers() -> Path:
    s = Svg(1200, 800)
    s.text(36, 48, "Level 2 · Containers", 22, "#0f172a", 700)
    s.text(36, 74, "The parts of the localisation server that run, and where its data lives.", 15, "#475569")
    s.boundary(350, 100, 820, 670, "Localisation server", "[Software System]")
    s.box(36, 160, 220, 150, "AR Portal app", "[Software System: Android]", "Staff and visitor modes.", EXTERNAL)
    s.person(146, 470, 220, 120, "Staff member", "[Person]", "Watches the server, moves the door.")
    s.box(390, 140, 300, 190, "HTTP API", "[Container: Python 3.13, FastAPI, Uvicorn]",
          "Localises clips on the graphics card, one at a time; maps, rooms, doors, build jobs.", CONTAINER)
    s.box(390, 470, 300, 170, "Monitoring panel", "[Container: HTML + JavaScript, own desktop window]",
          "Devices, requests, localisations, builds; the room plan in 3D; moving the door.", CONTAINER)
    s.box(850, 140, 290, 190, "Build worker", "[Container: Python process; ALIKED, LightGlue, COLMAP, Depth Anything V2]",
          "Builds the map, the room plan and the 3D model from an uploaded recording.", CONTAINER)
    s.store(850, 410, 290, 150, "Map store", "[Container: files, data/maps]",
            "Per room: features, 3D points, cameras, the door, plan, 3D model.")
    s.store(850, 590, 290, 130, "Incoming archive", "[Container: files, optional]",
            "Every clip and answer; localizations.csv.")
    s.arrow([(256, 235), (390, 235)], "Uploads, localises, saves doors", "HTTP/JSON, Wi-Fi", lx=323, ly=258, width=120, bg=True)
    s.arrow([(256, 560), (390, 560)], "Uses", "desktop window", lx=323, ly=582, width=120, bg=True)
    s.arrow([(540, 470), (540, 330)], "Reads state, sends changes", "HTTP/JSON", lx=528, ly=390, anchor="end", width=130)
    s.arrow([(690, 200), (850, 200)], "Starts a build", "subprocess + job file", lx=770, ly=166, width=170)
    s.arrow([(995, 330), (995, 410)], "Writes the map", "files", lx=1007, ly=368, anchor="start", width=130)
    s.arrow([(690, 290), (800, 290), (800, 470), (850, 470)], "Loads maps, saves doors", "files", lx=792, ly=345,
            anchor="end", width=100)
    s.arrow([(650, 330), (650, 410), (720, 410), (720, 650), (850, 650)], "Keeps what phones send", "files", lx=730,
            ly=560, anchor="start", width=110)
    s.legend(36, 786, [(PERSON, "Person", "person"), (EXTERNAL, "Other system", "rect"), (CONTAINER, "Container", "rect")])
    return s.save("c4-containers")


# ---------------------------------------------------------------- C4 level 3: components

def components() -> Path:
    s = Svg(1280, 900)
    s.text(36, 48, "Level 3 · Components", 22, "#0f172a", 700)
    s.text(36, 74, "Inside the HTTP API and the build worker: the modules of src/locserver and how a request moves through them.",
           15, "#475569")
    # HTTP API (the app stays outside the container's boundary)
    s.boundary(30, 100, 990, 420, "HTTP API", "[Container: FastAPI]")
    w, h = 210, 118
    xs = [60, 300, 540, 780, 1040]
    r1, r2 = 168, 336
    kw = dict(fg="#0b2545")
    s.box(xs[0], r1, w, h, "Routes", "[server.py]", "Endpoints, uploads, the panel's data.", COMPONENT, **kw)
    s.box(xs[1], r1, w, h, "Which room?", "[wifihint.py, bridge.py]", "Order of rooms to try; external services.",
          COMPONENT, **kw)
    s.box(xs[2], r1, w, h, "Localiser", "[localize.py, features.py]", "ALIKED, VLAD retrieval, LightGlue, PnP.",
          COMPONENT, **kw)
    s.box(xs[3], r1, w, h, "Alignment", "[geometry.py, responses.py]", "Map to the phone's AR world; the door's pose.",
          COMPONENT, **kw)
    s.box(xs[0], r2, w, h, "Monitor, archive", "[monitor.py, archive.py]", "Devices, request log, localisations.",
          COMPONENT, **kw)
    s.box(xs[1], r2, w, h, "Job manager", "[jobs.py]", "Queues builds, starts the worker, reads its progress.",
          COMPONENT, **kw)
    s.box(xs[2], r2, w, h, "GPU gate", "[gate.py]", "One request on the card at a time; the line.", COMPONENT, **kw)
    s.box(xs[3], r2, w, h, "Map access", "[mapstore.py]", "Reads maps, saves the door.", COMPONENT, **kw)
    s.box(xs[4], r1, 200, h, "AR Portal app", "[Software System]", "Staff and visitor modes.", EXTERNAL)
    yA = r1 + h / 2
    s.arrow([(xs[4] + 100, r1), (xs[4] + 100, 128), (xs[0] + w / 2, 128), (xs[0] + w / 2, r1)],
            "a clip and the phone's AR poses", "HTTP/JSON", lx=640, ly=124, width=400, bg=True)
    s.arrow([(xs[3] + w, yA), (xs[4], yA)])
    s.text(xs[4] + 100, r1 + h + 24, "answer: the room and", 13.5, "#334155", 600, "middle")
    s.text(xs[4] + 100, r1 + h + 41, "the door in AR coordinates", 13.5, "#334155", 600, "middle")
    for a, b in zip(xs[:3], xs[1:4]):
        s.arrow([(a + w, yA), (b, yA)])
    for x in (xs[0], xs[2], xs[3]):
        s.arrow([(x + w / 2, r1 + h), (x + w / 2, r2)])
    s.arrow([(xs[0] + w, r1 + h - 18), (xs[1] + 40, r1 + h - 18), (xs[1] + 40, r2)])
    # Build worker
    s.boundary(30, 560, 1220, 310, "Build worker", "[Container: Python process, python -m locserver.jobworker]")
    y2 = 600
    xs = [60, 300, 540, 780, 1020]  # the worker has no outside box: five columns inside its boundary
    s.box(xs[0], y2, w, h, "Job runner", "[jobworker.py]", "Reads the job file, reports progress.", COMPONENT, fg="#0b2545")
    s.box(xs[1], y2, w, h, "Capture readers", "[capture.py, recording.py]", "Video, images or an AR recording.",
          COMPONENT, fg="#0b2545")
    s.box(xs[2], y2, w, h, "Map builder", "[mapping.py]", "Frames, ALIKED, LightGlue, COLMAP: metric map.",
          COMPONENT, fg="#0b2545")
    s.box(xs[3], y2, w, h, "Room plan", "[roomstage.py, roomplan.py, roomnets.py]", "Depth, walls, corners, doorways.",
          COMPONENT, fg="#0b2545")
    s.box(xs[4], y2, w, h, "3D model, verdict", "[roommodel.py, scanquality.py]", "The room as a surface; good / re-record.",
          COMPONENT, fg="#0b2545")
    yB = 659
    for a, b in zip(xs[:-1], xs[1:]):
        s.arrow([(a + w, yB), (b, yB)], marker="arr")
    s.arrow([(xs[1] + w / 2, r2 + h), (xs[1] + w / 2, 540), (xs[0] + w / 2, 540), (xs[0] + w / 2, y2)], "starts",
            "subprocess", lx=xs[0] + w / 2 + 14, ly=576, anchor="start", width=120, bg=True)
    s.text(640, 768, "a recording:  Job runner  >  Capture readers  >  Map builder  >  Room plan  >  3D model and verdict",
           13.5, "#334155", 600, "middle")
    s.text(640, 792, "everything the worker makes is written to the map store (data/maps), where Map access reads it",
           13.5, "#475569", 400, "middle")
    s.legend(36, 892, [(COMPONENT, "Component (module files)", "rect"), (EXTERNAL, "Other system", "rect")])
    return s.save("c4-components")


def render(svg: Path) -> None:
    edge = shutil.which("msedge") or next((p for p in [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"] if Path(p).exists()), None)
    if not edge:
        print(f"{svg.name}: no Edge found, PNG not made")
        return
    vb = svg.read_text(encoding="utf-8").split('viewBox="')[1].split('"')[0].split()
    w, h = int(float(vb[2])), int(float(vb[3]))
    png = svg.with_suffix(".png")
    before = png.stat().st_mtime if png.exists() else 0
    with tempfile.TemporaryDirectory() as profile:  # own profile: never attach to an Edge that is already open
        try:
            subprocess.run([edge, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                            f"--user-data-dir={profile}", f"--window-size={w},{h}", f"--screenshot={png}",
                            svg.as_uri()], check=False, capture_output=True, timeout=90)
        except subprocess.TimeoutExpired:
            print(f"{png.name}: Edge did not finish in 90 s")
    ok = png.exists() and png.stat().st_mtime > before
    print(f"{png.name}: {'ok' if ok else 'failed'}")


if __name__ == "__main__":
    for make in (overview, context, containers, components):
        render(make())
