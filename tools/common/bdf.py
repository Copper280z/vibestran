"""Bulk Data card formatting shared by the deck generators.

Two styles:

- free field (comma separated): ``real`` and ``num`` format a real, ``free_card``
  writes a card whose fields run over continuation lines;
- small field (8-character columns): ``real8`` formats a real into one field and
  ``SmallFieldDeck`` collects cards, hands out IDs and writes the deck.
"""
import math
import re
from pathlib import Path


def parse_real(text):
    """A real read from a Bulk Data field, including Nastran's exponent without
    an E (1.5-3 is 1.5e-3); a blank field is 0."""
    text = text.strip()
    if not text:
        return 0.0
    m = re.match(r"^([+-]?[\d.]+)([+-]\d+)$", text)
    return float(m.group(1) + "e" + m.group(2)) if m else float(text)


def with_point(text):
    """A formatted real with the decimal point Nastran requires added if it is
    missing: '2' is '2.' and '1e-05' is '1.e-05'. Nastran reads a field
    without one as an integer, and vibestran rejects that in a real field."""
    if "." in text or not any(c.isdigit() for c in text):
        return text
    mantissa, e, exponent = text.partition("e")
    return f"{mantissa}.{e}{exponent}"


def real(v, digits=17):
    """A real for a free-field card, to `digits` significant digits (17, the
    default, round-trips a double), always with a decimal point."""
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"{v} is not a finite real")
    return with_point(f"{v:.{digits}g}")


def num(v):
    """A real for a free-field card, to 12 significant digits."""
    return real(v, 12)


def chunks(values, size):
    """Consecutive slices of at most size values."""
    for i in range(0, len(values), size):
        yield values[i:i + size]


def free_card(first, values=(), per_line=8):
    """A free-field card: the fields in first, then values, continued with '+'
    lines of per_line fields once the parent line's eight data fields are used."""
    head = list(first)
    values = list(values)
    room = 9 - len(head)
    if room < 0:
        raise ValueError(f"{head[0]}: {len(head) - 1} leading fields do not fit on one line")
    lines = [",".join(map(str, head + values[:room]))]
    lines += ["+," + ",".join(map(str, part)) for part in chunks(values[room:], per_line)]
    return "\n".join(lines) + "\n"


def hexa_card(eid, pid, grids):
    """A free-field CHEXA (8 grids) card."""
    return free_card(["CHEXA", eid, pid], grids)


def _short_exponent(text):
    return re.sub(r"E([+-])0*(\d+)", lambda m: f"E{m.group(1)}{m.group(2)}", text)


def real8(v):
    """A number in one 8-character small field, right-justified.

    A float always keeps a decimal point (200.0 is '200.' and 1e-05 is
    '1.e-05'), since Nastran reads a field without one as an integer."""
    if isinstance(v, int):
        return str(v).rjust(8)
    for digits in range(6, 0, -1):
        s = with_point(f"{v:.{digits}g}")
        if len(s) <= 8:
            return s.rjust(8)
    s = _short_exponent(f"{v:.3E}")
    if len(s) <= 8:
        return s.rjust(8)
    return _short_exponent(f"{v:.2E}").rjust(8)[:8]


def small_field(v):
    """One small field: strings right-justified as given, numbers through real8."""
    return str(v).rjust(8) if isinstance(v, str) else real8(v)


class SmallFieldDeck:
    """Bulk Data in 8-character fields, built a card at a time.

    Each ``new_*`` method hands out the next unused ID of its kind, starting at 1.
    ``text`` and ``write`` put the cards between the case control a generator
    supplies and ENDDATA."""

    def __init__(self):
        self.lines = []
        self._next = {"nid": 1, "eid": 1, "pid": 1, "mid": 1, "sid": 1}

    def _new(self, kind):
        value = self._next[kind]
        self._next[kind] += 1
        return value

    def new_nid(self):
        return self._new("nid")

    def new_eid(self):
        return self._new("eid")

    def new_pid(self):
        return self._new("pid")

    def new_mid(self):
        return self._new("mid")

    def new_sid(self):
        return self._new("sid")

    # --- writing ---
    def card(self, name, *fields):
        """Append a card: eight data fields on the first line, then continuation
        lines of eight. Trailing blank fields are dropped."""
        cells = [small_field(f) for f in fields]
        lines = [(name.ljust(8) + "".join(cells[:8])).rstrip()]
        lines += [("        " + "".join(part)).rstrip() for part in chunks(cells[8:], 8)]
        self.lines.extend(lines)

    def raw(self, line):
        self.lines.append(line)

    def comment(self, text=""):
        self.lines.append(f"${' ' + text if text else ''}")

    def blank(self):
        self.lines.append("$")

    def text(self, case_control, bulk_head=()):
        """The deck: case_control lines (executive control included), BEGIN BULK,
        bulk_head lines, the cards, ENDDATA."""
        return "\n".join([*case_control, "BEGIN BULK", *bulk_head, *self.lines, "ENDDATA"]) + "\n"

    def write(self, path, case_control, bulk_head=()):
        Path(path).write_text(self.text(case_control, bulk_head))

    # --- cards ---
    def grid(self, nid, x, y, z=0.0, cp=0, cd=0):
        self.card("GRID", nid, "" if cp == 0 else cp, x, y, z, "" if cd == 0 else cd)

    def cquad4(self, eid, pid, n1, n2, n3, n4):
        self.card("CQUAD4", eid, pid, n1, n2, n3, n4)

    def ctria3(self, eid, pid, n1, n2, n3):
        self.card("CTRIA3", eid, pid, n1, n2, n3)

    def chexa(self, eid, pid, nodes):
        if len(nodes) != 8:
            raise ValueError(f"CHEXA {eid}: expected 8 grids, got {len(nodes)}")
        self.card("CHEXA", eid, pid, *nodes)

    def cpenta(self, eid, pid, nodes):
        if len(nodes) != 6:
            raise ValueError(f"CPENTA {eid}: expected 6 grids, got {len(nodes)}")
        self.card("CPENTA", eid, pid, *nodes)

    def pshell(self, pid, mid, t, mid2=None):
        self.card("PSHELL", pid, mid, t, mid if mid2 is None else mid2)

    def psolid(self, pid, mid):
        self.card("PSOLID", pid, mid)

    def mat1(self, mid, E, G, nu, rho=0.0, alpha=None, tref=None):
        """MAT1; None leaves G, alpha or tref blank."""
        blank = lambda v: "" if v is None else v  # noqa: E731
        self.card("MAT1", mid, E, blank(G), nu, rho, blank(alpha), blank(tref))

    def spc1(self, sid, dofs, *nids):
        self.card("SPC1", sid, str(dofs), *nids)

    def spc(self, sid, nid, dofs, disp=0.0):
        self.card("SPC", sid, nid, str(dofs), disp)

    def force(self, sid, nid, cid, mag, fx, fy, fz):
        self.card("FORCE", sid, nid, cid, mag, fx, fy, fz)

    def moment(self, sid, nid, cid, mag, mx, my, mz):
        self.card("MOMENT", sid, nid, cid, mag, mx, my, mz)

    def pload2(self, sid, pressure, *eids):
        """Uniform pressure on shell elements."""
        self.card("PLOAD2", sid, pressure, *eids)

    def pload4(self, sid, eid, p, face_node1=None, face_node34=None):
        """Pressure on an element face, with optional explicit face grids."""
        self.card("PLOAD4", sid, eid, p, "", "", "",
                  "" if face_node1 is None else face_node1,
                  "" if face_node34 is None else face_node34)

    def temp(self, sid, *node_temps):
        """TEMP cards with up to three (grid, temperature) pairs each."""
        for part in chunks(node_temps, 3):
            self.card("TEMP", sid, *[v for pair in part for v in pair])

    def tempd(self, sid, temp):
        self.card("TEMPD", sid, temp)

    def cord2c(self, cid, rid, a, b, c):
        self.card("CORD2C", cid, rid, *a, *b, *c)

    def cord2s(self, cid, rid, a, b, c):
        self.card("CORD2S", cid, rid, *a, *b, *c)

    def rbe2(self, eid, gn, cm, *gmi):
        self.card("RBE2", eid, gn, str(cm), *gmi)

    def rbe3(self, eid, refgrid, refc, weight, ci, nodes):
        """RBE3 with a single weight group."""
        self.card("RBE3", eid, "", refgrid, str(refc), weight, str(ci), *nodes)
