"""netkeiba（db.netkeiba.com）から、手元データに足りない情報を取得する。

取れるもの:
  レースページ … 各馬の上がり3F、通過順、備考（出遅れ等）、netkeibaの馬ID
  馬ページ     … 父・母父、生年月日、セリ取引価格、産地

使い方（自分のPCで実行。途中で止めても、もう一度実行すれば続きから再開する）:
  python tools/netkeiba_fetch.py races  --ml data/ml_dataset.csv.gz
  python tools/netkeiba_fetch.py horses
  python tools/netkeiba_fetch.py build  --out data/external.csv
  python run.py train --ml data/ml_dataset.csv.gz --payouts data/payouts.csv.gz --external data/external.csv

注意:
  - netkeiba の利用規約では、取得したデータは私的利用の範囲に限られる。再配布・公開・商用利用はしない。
  - サーバーに負担をかけないよう、既定で1件ごとに2〜3秒あける（全件で40時間前後）。--delay を短くしない。
  - 403 が続いたらアクセスを止める。時間をおいてから再開する。
"""
from __future__ import annotations

import argparse
import gzip
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

BASE = "https://db.netkeiba.com"
CACHE = Path("cache/netkeiba")
UA = "Mozilla/5.0 (personal research; low-rate) keiba_ai"


# ---------------------------------------------------------------------------
# 解析（ネットに依存しない部分。tests/ でテストする）
# ---------------------------------------------------------------------------
def _id_from(href: str | None, kind: str) -> str | None:
    if not href:
        return None
    m = re.search(rf"/{kind}/(?:result/recent/|ped/)?([0-9a-zA-Z]+)/?", href)
    return m.group(1) if m else None


def _num(s: str):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def parse_race(html: bytes | str, race_id: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    t = soup.select_one("table.race_table_01")
    if t is None:
        return []
    rows = t.find_all("tr")
    heads = [re.sub(r"\s+", "", th.get_text()) for th in rows[0].find_all("th")]

    def col(name):
        for i, h in enumerate(heads):
            if h.startswith(name):
                return i
        return None

    i_um, i_horse, i_pass, i_l3f = col("馬番"), col("馬名"), col("通過"), col("上り")
    i_jockey, i_trainer, i_remark = col("騎手"), col("調教師"), col("備考")
    out = []
    for tr in rows[1:]:
        td = tr.find_all("td")
        if len(td) < len(heads):
            continue

        def txt(i):
            return td[i].get_text(strip=True) if i is not None else None

        def link(i):
            a = td[i].find("a") if i is not None else None
            return a.get("href") if a else None

        um = _num(txt(i_um))
        if um is None:
            continue
        out.append({
            "race_id": str(race_id),
            "horse_number": int(um),
            "nk_horse_id": _id_from(link(i_horse), "horse"),
            "nk_jockey_id": _id_from(link(i_jockey), "jockey"),
            "nk_trainer_id": _id_from(link(i_trainer), "trainer"),
            "passing": txt(i_pass),
            "last3f": _num(txt(i_l3f)),
            "remark": txt(i_remark) or None,
        })
    return out


def parse_horse(html: bytes | str, nk_horse_id: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    rec = {"nk_horse_id": nk_horse_id}
    blood = soup.select_one("table.blood_table")
    if blood is not None:
        cells = blood.find_all("td")
        # 並び: 父, 父父, 父母, 母, 母父, 母母
        names = [c.get_text(strip=True) for c in cells]
        ids = [_id_from((c.find("a") or {}).get("href") if c.find("a") else None, "horse") for c in cells]
        if len(names) >= 6:
            rec.update(sire=names[0], sire_id=ids[0], dam=names[3], damsire=names[4], damsire_id=ids[4])
    prof = soup.select_one("table.db_prof_table")
    if prof is not None:
        for tr in prof.find_all("tr"):
            th, td = tr.find("th"), tr.find("td")
            if not th or not td:
                continue
            k, v = th.get_text(strip=True), td.get_text(" ", strip=True)
            if k == "生年月日":
                m = re.match(r"(\d{4})年(\d{1,2})月(\d{1,2})日", v)
                if m:
                    rec["birth_date"] = f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
            elif k == "セリ取引価格":
                m = re.match(r"([\d,]+)万円", v)
                rec["sale_price"] = float(m.group(1).replace(",", "")) if m else None
            elif k == "産地":
                rec["birth_place"] = v
    # 獲得賞金・通算成績は「現在」の値で未来の情報を含むため取らない
    return rec


# ---------------------------------------------------------------------------
# 取得（キャッシュつき・低頻度）
# ---------------------------------------------------------------------------
class Fetcher:
    def __init__(self, delay: float):
        import requests
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.delay = delay
        self.n403 = 0

    def get(self, url: str, path: Path) -> bool:
        if path.exists():
            return True
        for attempt in range(4):
            time.sleep(self.delay + random.uniform(0, self.delay / 2))
            try:
                r = self.s.get(url, timeout=30)
            except Exception as e:  # noqa: BLE001
                print(f"  通信エラー {e}; 待って再試行", file=sys.stderr)
                time.sleep(30 * (attempt + 1))
                continue
            if r.status_code == 200:
                self.n403 = 0
                path.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(path, "wb") as f:
                    f.write(r.content)
                return True
            if r.status_code == 404:
                return False
            if r.status_code in (403, 429):
                self.n403 += 1
                if self.n403 >= 3:
                    sys.exit("アクセスが拒否され続けています（403/429）。数時間おいてから再開してください。")
                time.sleep(300)
                continue
            time.sleep(60 * (attempt + 1))
        return False


def _progress(i, n, t0):
    if i % 50 == 0 or i == n:
        el = time.time() - t0
        eta = el / max(i, 1) * (n - i)
        print(f"  {i:,}/{n:,}  残り約{eta / 3600:.1f}時間", flush=True)


def cmd_races(a):
    ml = pd.read_csv(a.ml, usecols=["race_id", "year", "is_jump"], encoding="utf-8-sig")
    ml = ml[(ml["year"] >= a.year_from) & (ml["year"] <= a.year_to)]
    if not a.include_jump:
        ml = ml[ml["is_jump"] != 1]
    ids = sorted(ml["race_id"].astype(str).unique())
    todo = [r for r in ids if not (CACHE / "race" / f"{r}.html.gz").exists()][: a.limit or None]
    print(f"レース {len(ids):,}件中 未取得 {len(todo):,}件")
    f, t0 = Fetcher(a.delay), time.time()
    for i, rid in enumerate(todo, 1):
        f.get(f"{BASE}/race/{rid}/", CACHE / "race" / f"{rid}.html.gz")
        _progress(i, len(todo), t0)


def _race_rows() -> pd.DataFrame:
    rows = []
    for p in sorted((CACHE / "race").glob("*.html.gz")):
        with gzip.open(p) as fh:
            rows += parse_race(fh.read(), p.name.split(".")[0])
    return pd.DataFrame(rows)


def cmd_horses(a):
    rr = _race_rows()
    ids = sorted(rr["nk_horse_id"].dropna().unique())
    todo = [h for h in ids if not (CACHE / "horse" / f"{h}.html.gz").exists()][: a.limit or None]
    print(f"馬 {len(ids):,}頭中 未取得 {len(todo):,}頭")
    f, t0 = Fetcher(a.delay), time.time()
    for i, hid in enumerate(todo, 1):
        f.get(f"{BASE}/horse/{hid}/", CACHE / "horse" / f"{hid}.html.gz")
        _progress(i, len(todo), t0)


def cmd_build(a):
    rr = _race_rows()
    hs = []
    for p in sorted((CACHE / "horse").glob("*.html.gz")):
        with gzip.open(p) as fh:
            hs.append(parse_horse(fh.read(), p.name.split(".")[0]))
    hd = pd.DataFrame(hs)
    out = rr.merge(hd, on="nk_horse_id", how="left") if len(hd) else rr
    keep = ["race_id", "horse_number", "nk_horse_id", "last3f", "passing", "remark",
            "sire_id", "sire", "damsire_id", "damsire", "birth_date", "sale_price", "birth_place"]
    out = out[[c for c in keep if c in out.columns]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"{a.out}: {len(out):,}行（上がり3Fあり {out['last3f'].notna().mean():.0%}"
          + (f"、父あり {out['sire_id'].notna().mean():.0%}" if "sire_id" in out else "") + "）")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("races")
    r.add_argument("--ml", required=True)
    r.add_argument("--year-from", type=int, default=2015)
    r.add_argument("--year-to", type=int, default=2100)
    r.add_argument("--include-jump", action="store_true")
    r.add_argument("--delay", type=float, default=2.0)
    r.add_argument("--limit", type=int, default=0, help="試しに少数だけ取るとき")
    h = sub.add_parser("horses")
    h.add_argument("--delay", type=float, default=2.0)
    h.add_argument("--limit", type=int, default=0)
    b = sub.add_parser("build")
    b.add_argument("--out", default="data/external.csv")
    a = ap.parse_args()
    if getattr(a, "delay", 2.0) < 1.0:
        sys.exit("--delay は1秒以上にしてください")
    {"races": cmd_races, "horses": cmd_horses, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
