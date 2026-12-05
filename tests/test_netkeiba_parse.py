"""netkeibaページ解析のテスト（保存したサンプルHTMLを使う。ネット接続は不要）。"""
from pathlib import Path

from tools.netkeiba_fetch import parse_horse, parse_race

FX = Path(__file__).parent / "fixtures"


def test_parse_race():
    rows = parse_race((FX / "nk_race.html").read_bytes(), "201506010101")
    assert len(rows) == 2
    r0, r1 = rows
    assert r0["horse_number"] == 5 and r0["nk_horse_id"] == "2012105911"
    assert r0["last3f"] == 38.0 and r0["passing"] == "2-2"
    assert r0["nk_jockey_id"] == "01043" and r0["nk_trainer_id"] == "01127"
    assert r1["last3f"] == 38.3 and r1["remark"] == "出遅れ"


def test_parse_horse():
    h = parse_horse((FX / "nk_horse.html").read_bytes(), "2012105911")
    assert h["sire"] == "ゴールドアリュール" and h["sire_id"] == "1999106689"
    assert h["damsire"] == "ロックオブジブラルタル" and h["damsire_id"] == "000a00fd4c"
    assert h["birth_date"] == "2012-05-20" and h["sale_price"] == 1404.0
    assert "通算成績" not in h and "prize" not in h
