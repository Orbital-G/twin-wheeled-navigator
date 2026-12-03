"""jlcparts (yaqwsx) のカテゴリファイルと, 基本部品/推奨拡張部品の一覧 (CDFER) を合わせて検索する"""
import gzip, json, glob, csv, re
DATA = "/home/claude/yaqwsx/jlcparts/data"
TYPES = "/home/claude/cdfer/jlcpcb-parts-database/scraped/assembly-details.csv"
_types = {("C" + r["lcsc"]): ("基本" if r["Component Library Type"] == "base" else "推奨拡張")
          for r in csv.DictReader(open(TYPES))}
DB = {}
for f in glob.glob(DATA + "/browse-components-*.jsonl.gz"):
    cat = f.split("browse-components-")[1].split("__")[0]
    with gzip.open(f, "rt") as fh:
        hdr = json.loads(fh.readline())
        for line in fh:
            r = json.loads(line)
            d = {k: r[i] for k, i in hdr.items()}
            d["cat"] = cat
            DB[d["lcsc"]] = d


def kind(c):
    return _types.get(c, "拡張")


def price1(d):
    p = d.get("price") or []
    return p[0]["price"] if p else None


def find(cat_re, desc_re, only_cheap=False, minstock=50, limit=20):
    out = []
    for c, d in DB.items():
        if not re.search(cat_re, d["cat"]): continue
        if not re.search(desc_re, (d["mfr"] or "") + " " + (d["description"] or ""), re.I): continue
        k = kind(c)
        if only_cheap and k == "拡張": continue
        if (d.get("stock") or 0) < minstock: continue
        out.append((k != "基本", k == "拡張", -(d.get("stock") or 0), c, k, d["mfr"], d.get("stock"), price1(d), d["description"][:110]))
    out.sort()
    for o in out[:limit]:
        print(f"{o[3]:>10} {o[4]:5} stock={o[6]:>7} ${o[7]}  {o[5]} | {o[8]}")
    if not out: print("  (none)")


def info(c):
    d = DB.get(c)
    if not d: return f"{c}: データなし"
    return f"{c} {kind(c)} stock={d.get('stock')} ${price1(d)} {d['mfr']} | {d['description'][:100]}"
