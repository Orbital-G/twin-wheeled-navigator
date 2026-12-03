"""JLC で組んだ場合と, 基板 + ステンシルで自分で組んだ場合の費用の見積もり"""
import sys, csv, collections, json
sys.path.insert(0, "/home/claude/twr/elec/ib/jlc")
from jlcdb import DB, kind, price1
from parts import PARTS
JPY = 160.0
TYPES = {("C" + r["lcsc"]): r for r in csv.DictReader(open("/home/claude/cdfer/jlcpcb-parts-database/scraped/assembly-details.csv"))}
BOARDS = 2
EXTRA_PRICE = {}
JOINTS = int(open("jlc/joints.txt").read())     # jlc_files.py が数えた 1 枚の SMD はんだ点数
lines = collections.OrderedDict()
for p in PARTS:
    if p["ref"].startswith(("H", "TP")) or p.get("asm") in ("手", "手持ち"): continue
    lines.setdefault(p["LCSC"], []).append(p["ref"])
rows = []; parts_usd = 0; ext = []; pref = []; basic = []
for c, refs in lines.items():
    d = DB.get(c); k = kind(c)
    stock = d.get("stock") if d else "未取得 (基本部品)"
    t = TYPES.get(c)
    moq = int(t["Min Order Qty"]) if t else 1
    p1 = (price1(d) if d else EXTRA_PRICE.get(c)) or 0
    attr = int(t["Attrition Qty"]) if t else (2 if p1 < 0.1 else 0)
    need = BOARDS * len(refs) + attr
    qty = max(moq, need)
    tiers = (d.get("price") or []) if d else []
    unit = next((t["price"] for t in tiers if t["qFrom"] <= qty and (t["qTo"] is None or qty <= t["qTo"])), price1(d) if d else EXTRA_PRICE.get(c))
    cost = qty * (unit or 0)
    parts_usd += cost
    (ext if k == "拡張" else pref if k == "推奨拡張" else basic).append(c)
    mfr = d["mfr"] if d else next(p for p in PARTS if p["ref"] == refs[0])["val"]
    rows.append([c, mfr, ",".join(refs), len(refs), k, stock, unit, qty, round(cost, 3)])
fees = dict(setup=8.18, stencil=1.53, ext_load=3.07 * len(ext), joints=0.0016 * JOINTS * BOARDS)
pcb = 2.0                                # 基板 5 枚 (2 層, 100x100 以下)
total = sum(fees.values()) + parts_usd + pcb
print(json.dumps(dict(n_lines=len(rows), basic=len(basic), pref=len(pref), ext=len(ext), ext_list=ext,
                      parts_usd=round(parts_usd, 2), fees={k: round(v, 2) for k, v in fees.items()},
                      pcb=pcb, total_usd=round(total, 2), total_jpy=round(total * JPY)), ensure_ascii=False, indent=1))
with open("jlc/cost_lines.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["LCSC", "型番", "番号", "1枚の数", "区分", "JLC在庫", "単価USD", "注文数(2枚分)", "小計USD"]); w.writerows(rows)
for r in rows: print(r)
