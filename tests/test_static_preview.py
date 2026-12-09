"""Static preview in docs/ (issue #37): built by scripts/build_static_preview.py.

These tests run on the committed files (no model, no data): the preview must stay identical to the live
page apart from its data script, contain IDRiD photos only, credit them, and load nothing from outside.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
pytestmark = pytest.mark.skipif(not (DOCS / "preview-data.js").exists(), reason="static preview not built")

N_READINGS = 1 + 6 * 4          # unchanged photo + each setting alone at its 4 other positions
VIEWS = {"photo", "seen", "evidence"}


def data() -> dict:
    js = (DOCS / "preview-data.js").read_text(encoding="utf-8")
    m = re.search(r"window\.OG_PREVIEW = (\{.*\});\s*$", js, re.S)
    assert m, "preview-data.js must only set window.OG_PREVIEW"
    return json.loads(m.group(1))


def test_page_is_the_live_page_plus_its_data_script():
    live = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    assert page == live.replace("<script>\nconst I18N =", '<script src="preview-data.js"></script>\n<script>\nconst I18N =', 1), \
        "docs/index.html is out of date: run python scripts/build_static_preview.py --page-only"
    assert re.findall(r'<script[^>]+src="([^"]+)"', page) == ["preview-data.js"]


def test_idrid_photos_only_with_full_readings():
    d = data()
    gallery = d["meta"]["gallery"]
    assert gallery and all(g["hospital"] == "idrid" for g in gallery), "the preview may contain IDRiD photos only"
    assert sorted(g["grade"] for g in gallery) == [0, 1, 2, 3, 4]
    assert {s["id"] for s in d["sources"]} == {g["id"] for g in gallery}
    assert all(re.fullmatch(r"IDRiD_\d{3}_test", s["idrid_id"]) for s in d["sources"]), "official IDRiD test images"
    for g in gallery:
        r = d["readings"][g["id"]]
        expected = {"base"} | {f"{k}:{i}" for k, lv in d["levels"].items() for i in range(len(lv))
                               if lv[i] != {"resolution": 1.0}.get(k, 0.0)}
        assert set(r) == expected and len(r) == N_READINGS, f"{g['id']}: readings {sorted(set(r) ^ expected)}"
        for key, rd in r.items():
            assert set(rd["images"]) == VIEWS
            assert rd["true_grade"] == g["grade"] and rd["hospital"] == "idrid"
            assert 0 <= rd["p_referable"] <= 1 and len(rd["mean"]) == 5 and len(rd["members"]) == d["models"]


def test_every_image_exists_and_nothing_else_is_shipped():
    d = data()
    referenced = {g["thumb"] for g in d["meta"]["gallery"]}
    referenced |= {p for r in d["readings"].values() for rd in r.values() for p in rd["images"].values()}
    on_disk = {p.relative_to(DOCS).as_posix() for p in (DOCS / "img").rglob("*") if p.is_file()}
    assert referenced == on_disk, f"missing: {sorted(referenced - on_disk)[:5]}, unreferenced: {sorted(on_disk - referenced)[:5]}"
    assert all(p.endswith(".jpg") for p in on_disk)
    allowed_top = {"index.html", "preview-data.js", "ATTRIBUTION.md", ".nojekyll", "img", "fonts"}
    assert {p.name for p in DOCS.iterdir()} <= allowed_top, "unexpected files in docs/"
    assert not list(DOCS.rglob("*.pt")) and not list(DOCS.rglob("*.npy")), "no weights or arrays"
    size = sum(p.stat().st_size for p in DOCS.rglob("*") if p.is_file())
    assert size < 6 * 2**20, f"preview is {size / 2**20:.1f} MB"


def test_attribution_and_licences():
    att = (DOCS / "ATTRIBUTION.md").read_text(encoding="utf-8")
    for needed in ("CC BY 4.0", "creativecommons.org/licenses/by/4.0", "10.21227/H25W98", "10.3390/data3030025",
                   "Porwal", "Changes made", "not a medical device", "No APTOS or EyePACS image"):
        assert needed in att, f"ATTRIBUTION.md lacks '{needed}'"
    for s in data()["sources"]:
        assert s["idrid_id"] in att, f"{s['idrid_id']} not listed in ATTRIBUTION.md"
    for lic in ("OFL-Archivo.txt", "OFL-AtkinsonHyperlegible.txt"):
        assert (DOCS / "fonts" / lic).exists()
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    assert 'id="attrib"' in page and 'href="https://creativecommons.org/licenses/by/4.0/"' in page


def test_nothing_loaded_from_outside():
    js = (DOCS / "preview-data.js").read_text(encoding="utf-8")
    assert not re.search(r"https?://", js), "readings must reference local files only"
    assert "data:image" not in js, "images are separate files, not inlined"


def test_preview_notice_is_a_discreet_line_at_the_end_and_disclaimer_stays_on_top():
    """#40: the 'static preview' notice sits after the footer as one short line with a 'more info' toggle;
    the research-prototype disclaimer stays in the hero, above the photos."""
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    body = page.split("<body>", 1)[1]
    pos = {k: body.find(v) for k, v in {"disclaimer": 'data-i18n="disclaimer"', "tray": 'id="tray"',
                                        "footer": "<footer", "notice": 'id="previewbar"', "attrib": 'id="attrib"'}.items()}
    assert all(v >= 0 for v in pos.values()), pos
    assert pos["disclaimer"] < pos["tray"], "the disclaimer must stay at the top"
    assert pos["footer"] < pos["notice"] < pos["attrib"], "the preview notice belongs at the end, before the attribution"
    assert re.search(r'<button[^>]*id="previewmore"[^>]*aria-expanded="false"[^>]*aria-controls="previewnote"', body)
    assert re.search(r'id="previewnote"[^>]*hidden', body), "the full explanation is collapsed by default"
