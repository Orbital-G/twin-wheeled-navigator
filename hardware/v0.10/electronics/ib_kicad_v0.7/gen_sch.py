"""parts.py から KiCad 7 の回路図 (.kicad_sch) と部品ライブラリを作る"""
import copy, math, sys, uuid, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sexp import parse, dump, find, find1, Sym
from parts import PARTS, PWR_FLAGS, BLOCKS

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "twr_ib"
LIBDIR = "/usr/share/kicad/symbols/"
U = lambda: str(uuid.uuid4())
_libcache = {}


def libroot(lib):
    if lib not in _libcache:
        path = os.path.join(HERE, "twr.kicad_sym") if lib == "TWR" else LIBDIR + lib + ".kicad_sym"
        _libcache[lib] = parse(open(path).read())[0]
    return _libcache[lib]


def make_twr_lib():
    """Q_PMOS_SO8: Device:Q_PMOS_GDS の絵に S=1,2,3 G=4 D=5 のピンを付けたもの"""
    src = [s for s in find(libroot("Device"), "symbol") if s[1] == "Q_PMOS_GDS"][0]
    sym = copy.deepcopy(src)
    sym[1] = "Q_PMOS_SO8"
    for sub in find(sym, "symbol"):
        sub[1] = sub[1].replace("Q_PMOS_GDS", "Q_PMOS_SO8")
        newpins = []
        for p in find(sub, "pin"):
            no = find1(p, "number"); nm = find1(p, "name")[1]
            if nm == "G": no[1] = "4"
            elif nm == "D": no[1] = "5"
            elif nm == "S":
                no[1] = "1"
                for k in ("2", "3"):
                    q = copy.deepcopy(p); find1(q, "number")[1] = k
                    if Sym("hide") not in q: q.insert(3, Sym("hide"))
                    newpins.append(q)
        sub.extend(newpins)
    for pr in find(sym, "property"):
        if pr[1] == "Footprint": pr[2] = "Package_SO:PowerPAK_SO-8_Single"
        if pr[1] == "Value": pr[2] = "Q_PMOS_SO8"
        if pr[1] == "ki_description": pr[2] = "P-MOSFET, S=1,2,3 G=4 D=5 (PowerDI5060-8 / PowerPAK SO-8)"
    root = [Sym("kicad_symbol_lib"), [Sym("version"), 20220914], [Sym("generator"), Sym("twr_gen")], sym]
    open(os.path.join(HERE, "twr.kicad_sym"), "w").write(dump(root) + "\n")


def ic_symbol(name, fp, desc, left, right, half_w=12.7):
    """長方形の IC 記号: 左右にピンを並べる (None は 1 段空ける)"""
    n = max(len(left), len(right))
    top = snap((n - 1) * 2.54 / 2)
    body = [Sym("symbol"), f"{name}_0_1",
            [Sym("rectangle"), [Sym("start"), -half_w, top + 2.54], [Sym("end"), half_w, top - n * 2.54],
             [Sym("stroke"), [Sym("width"), 0.254], [Sym("type"), Sym("default")]], [Sym("fill"), [Sym("type"), Sym("background")]]]]
    pins = [Sym("symbol"), f"{name}_1_1"]
    for side, lst in ((-1, left), (1, right)):
        for i, e in enumerate(lst):
            if e is None: continue
            no, nm, et = e
            x, y = side * (half_w + 2.54), top - i * 2.54
            pins.append([Sym("pin"), Sym(et), Sym("line"), [Sym("at"), x, y, 0 if side < 0 else 180], [Sym("length"), 2.54],
                         [Sym("name"), nm, eff()], [Sym("number"), no, eff()]])
    def prop(k, v, x, y, hide=False):
        return [Sym("property"), k, v, [Sym("at"), x, y, 0], eff(hide=hide)]
    return [Sym("symbol"), name, [Sym("in_bom"), Sym("yes")], [Sym("on_board"), Sym("yes")],
            prop("Reference", "U", -half_w, top + 3.81), prop("Value", name, half_w - 5.0, top + 3.81),
            prop("Footprint", fp, 0, 0, True), prop("Datasheet", "~", 0, 0, True), prop("ki_description", desc, 0, 0, True),
            body, pins]


def flat_symbol(lib_id):
    lib, name = lib_id.split(":")
    root = libroot(lib)
    syms = {s[1]: s for s in find(root, "symbol")}
    s = copy.deepcopy(syms[name])
    ext = find1(s, "extends")
    if ext:
        parent = copy.deepcopy(syms[ext[1]])
        pprops = {p[1]: p for p in find(parent, "property")}
        cprops = {p[1]: p for p in find(s, "property")}
        pprops.update(cprops)
        out = [Sym("symbol"), lib_id]
        for e in parent[2:]:
            if isinstance(e, list) and e[0] in ("property", "symbol"): continue
            out.append(e)
        out += list(pprops.values())
        for sub in find(parent, "symbol"):
            sub[1] = sub[1].replace(ext[1], name, 1); out.append(sub)
        s = out
    else:
        s[1] = lib_id
    return s


def sym_pins(fs):
    pins = []
    for sub in find(fs, "symbol"):
        for p in find(sub, "pin"):
            at = find1(p, "at")
            pins.append(dict(no=find1(p, "number")[1], name=find1(p, "name")[1], etype=str(p[1]),
                             x=float(at[1]), y=float(at[2]), a=int(float(at[3]))))
    return pins


def snap(v, g=2.54):
    return round(v / g) * g


def tw(s):
    return 1.0 * len(s) + 1.0


def eff(size=1.27, justify=None, hide=False):
    e = [Sym("effects"), [Sym("font"), [Sym("size"), size, size]]]
    if justify: e.append([Sym("justify")] + [Sym(j) for j in justify.split()])
    if hide: e.append(Sym("hide"))
    return e


class Sheet:
    def __init__(self):
        self.root_uuid = U()
        self.items = []
        self.libs = {}
        self.npwr = 0

    def lib(self, lib_id):
        if lib_id not in self.libs: self.libs[lib_id] = flat_symbol(lib_id)
        return self.libs[lib_id]

    def label(self, net, x, y, ang):
        just = {0: "left bottom", 180: "right bottom", 90: "left bottom", 270: "right bottom"}[ang]
        self.items.append([Sym("label"), net, [Sym("at"), x, y, ang], [Sym("fields_autoplaced")], eff(justify=just), [Sym("uuid"), U()]])

    def wire(self, a, b):
        self.items.append([Sym("wire"), [Sym("pts"), [Sym("xy"), a[0], a[1]], [Sym("xy"), b[0], b[1]]],
                           [Sym("stroke"), [Sym("width"), 0], [Sym("type"), Sym("default")]], [Sym("uuid"), U()]])

    def nc(self, x, y):
        self.items.append([Sym("no_connect"), [Sym("at"), x, y], [Sym("uuid"), U()]])

    def text(self, s, x, y, size=2.54):
        self.items.append([Sym("text"), s, [Sym("at"), x, y, 0], eff(size, "left bottom"), [Sym("uuid"), U()]])

    def footprint_geom(self, part):
        """インスタンス原点から見たピン端, 引き出し線の先, ラベルの外形 (回路図座標)"""
        fs = self.lib(part["lib"])
        geo = []
        seen = set()
        for p in sym_pins(fs):
            ex, ey = p["x"], -p["y"]
            dx, dy = -round(math.cos(math.radians(p["a"]))), round(math.sin(math.radians(p["a"])))
            net = part["nets"].get(p["no"], "__missing__")
            key = (round(ex, 2), round(ey, 2))
            if key in seen: continue
            seen.add(key)
            geo.append(dict(pin=p, e=(ex, ey), d=(dx, dy), net=net))
        return geo

    def bbox(self, part):
        geo = self.footprint_geom(part)
        xs, ys = [0.0], [0.0]
        for g in geo:
            ex, ey = g["e"]; dx, dy = g["d"]
            xs.append(ex); ys.append(ey)
            if g["net"]:
                L = 2.54 + tw(g["net"])
                xs.append(ex + dx * L); ys.append(ey + dy * L)
                xs += [ex + dx * 2.54 - 1.5, ex + dx * 2.54 + 1.5] if dx == 0 else []
                ys += [ey + dy * 2.54 - 1.5, ey + dy * 2.54 + 1.5] if dy == 0 else []
        # 本体と参照記号の分
        xs += [min(xs) - 1.5, max(xs) + max(7.0, 1.05 * len(part['val']) + 3.0)]; ys += [min(ys) - 2.0, max(ys) + 2.0]
        return min(xs), min(ys), max(xs), max(ys)

    def place(self, part, X, Y):
        fs = self.lib(part["lib"])
        inst = [Sym("symbol"), [Sym("lib_id"), part["lib"]], [Sym("at"), X, Y, 0], [Sym("unit"), 1],
                [Sym("in_bom"), Sym("yes")], [Sym("on_board"), Sym("yes")], [Sym("dnp"), Sym("no")],
                [Sym("uuid"), U()]]
        props = {p[1]: p for p in find(fs, "property")}
        vals = dict(Reference=part["ref"], Value=part["val"], Footprint=part["fp"])
        ref_hidden = part["ref"].startswith("#")
        for k in ("Reference", "Value", "Footprint", "Datasheet"):
            lp = props.get(k)
            at = find1(lp, "at") if lp else [Sym("at"), 0, 0, 0]
            e = copy.deepcopy(find1(lp, "effects")) if lp else eff(hide=True)
            if k in ("Footprint", "Datasheet") and Sym("hide") not in e: e.append(Sym("hide"))
            v = vals.get(k, lp[2] if lp else "~")
            inst.append([Sym("property"), k, v, [Sym("at"), X + float(at[1]), Y - float(at[2]), int(float(at[3]))], e])
        for extra in ("LCSC", "desc"):
            if part.get(extra):
                nm = "LCSC" if extra == "LCSC" else "説明"
                inst.append([Sym("property"), nm, part[extra], [Sym("at"), X, Y, 0], eff(hide=True)])
        for p in sym_pins(fs):
            inst.append([Sym("pin"), p["no"], [Sym("uuid"), U()]])
        inst.append([Sym("instances"), [Sym("project"), PROJ, [Sym("path"), "/" + self.root_uuid,
                                                               [Sym("reference"), part["ref"]], [Sym("unit"), 1]]]])
        self.items.append(inst)
        for g in self.footprint_geom(part):
            ex, ey = X + g["e"][0], Y + g["e"][1]
            dx, dy = g["d"]
            if g["net"] == "__missing__":
                raise SystemExit(f"{part['ref']} pin {g['pin']['no']} にネットがない")
            if g["net"] is None:
                self.nc(ex, ey); continue
            sx, sy = ex + dx * 2.54, ey + dy * 2.54
            self.wire((ex, ey), (sx, sy))
            ang = {(1, 0): 0, (-1, 0): 180, (0, -1): 90, (0, 1): 270}[(dx, dy)]
            self.label(g["net"], sx, sy, ang)

    def pwr_flag(self, net, X, Y):
        self.npwr += 1
        part = dict(ref=f"#FLG0{self.npwr}", lib="power:PWR_FLAG", val="PWR_FLAG", fp="", nets={"1": net})
        self.place(part, X, Y)

    def save(self, path, title):
        libs = [Sym("lib_symbols")] + list(self.libs.values())
        doc = [Sym("kicad_sch"), [Sym("version"), 20230121], [Sym("generator"), Sym("eeschema")],
               [Sym("uuid"), self.root_uuid], [Sym("paper"), "A2"],
               [Sym("title_block"), [Sym("title"), title], [Sym("date"), "2026-12-03"], [Sym("rev"), "v0.7"],
                [Sym("company"), "Twin-Wheeled Robot"],
                [Sym("comment"), 1, "parts.py から gen_sch.py で生成。ラベル名が同じピン同士がつながる"]],
               libs] + self.items + [[Sym("sheet_instances"), [Sym("path"), "/", [Sym("page"), "1"]]]]
        open(path, "w").write(dump(doc) + "\n")


# 各ブロックの左上 (mm) と幅
REGION = {1: (20, 30, 175), 3: (205, 30, 120), 4: (335, 30, 230),
          2: (20, 135, 300), 5: (330, 135, 235),
          6: (20, 250, 215), 7: (245, 250, 205), 8: (460, 250, 110), 9: (460, 375, 110)}


def build():
    make_twr_lib()
    sh = Sheet()
    by_block = {}
    for p in PARTS: by_block.setdefault(p["block"], []).append(p)
    for b, parts in by_block.items():
        x0, y0, w = REGION[b]
        sh.text(BLOCKS[b], x0, y0 - 4.0, 2.54)
        x, y, rowh = x0, y0, 0.0
        for p in parts:
            bx0, by0, bx1, by1 = sh.bbox(p)
            pw, ph = bx1 - bx0, by1 - by0
            if x + pw > x0 + w and x > x0:
                x, y, rowh = x0, y + rowh + 5.08, 0.0
            X, Y = snap(x - bx0), snap(y - by0)
            sh.place(p, X, Y)
            x += pw + 2.54; rowh = max(rowh, ph)
        if b == 4:
            for i, net in enumerate(PWR_FLAGS):
                sh.pwr_flag(net, snap(x0 + 10 + 45 * i), snap(y0 + 90))
    sh.text("電源の目印 (PWR_FLAG)", REGION[4][0], REGION[4][1] + 80, 1.8)
    out = os.path.join(HERE, PROJ + ".kicad_sch")
    sh.save(out, "統合基板 v0.7 (電源, ラッチ, 緊急停止, 5 V, Pi 4 へ 40P リボン)")
    print("wrote", out, len(PARTS), "parts")


if __name__ == "__main__":
    build()
