"""Shift Lab page (app/static/index.html): translation dictionary and theme switch.

Static checks only (no browser, no model): the page must stay self-consistent when strings are
added or edited. The manual check list for what a static test cannot see is in app/CHECKLIST.md.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "app" / "static" / "index.html"
HTML = PAGE.read_text(encoding="utf-8")
LANGS = ("en", "fr")
PROTECTED = ("APTOS", "IDRiD", "EyePACS", "Grad-CAM", "QWK", "AUC", "OculoGuard", "ResNet50")
# keys built at run time from a prefix and a known set of suffixes
DYNAMIC = {
    "ctl.": {"blur", "resolution", "exposure", "warmth", "noise", "fov_cut"},
    "note.": {"photo", "seen", "evidence"},
    "alt.": {"photo", "seen", "evidence"},
    "grade.": {"0", "1", "2", "3", "4"},
    "strip.": {"aptos", "idrid", "eyepacs"},
    "hosp.": {"aptos.desc", "idrid.desc", "eyepacs.desc"},
}


def dictionary() -> dict:
    m = re.search(r'<script type="application/json" id="i18n">(.*?)</script>', HTML, re.S)
    assert m, "translation dictionary <script id=i18n> not found"
    return json.loads(m.group(1))


def script() -> str:
    return "\n".join(re.findall(r"<script>(.*?)</script>", HTML, re.S))


def used_keys() -> set[str]:
    keys = set(re.findall(r'data-i18n(?:-aria|-alt|-title)?="([\w.]+)"', HTML))
    keys |= set(re.findall(r"""\bt\(\s*["']([\w.]+)["']""", script()))
    # ternaries such as t(v > 0 ? "warmth.warm" : "warmth.cool")
    keys |= set(re.findall(r"""["']((?:warmth|ui\.theme|call|err|truth|intro|preview)\.[\w.]+)["']""", script()))
    for prefix, suffixes in DYNAMIC.items():
        keys |= {prefix + s for s in suffixes}
    return keys


I18N = dictionary()


def test_every_key_has_both_languages():
    for key, entry in I18N.items():
        assert set(entry) == set(LANGS), f"{key}: languages {sorted(entry)}"
        for lang in LANGS:
            assert isinstance(entry[lang], str) and entry[lang].strip(), f"{key}: empty {lang} string"


def test_every_key_used_by_the_page_exists():
    missing = sorted(k for k in used_keys() if k not in I18N)
    assert not missing, f"keys used in the page but missing from the dictionary: {missing}"


def test_no_unused_keys():
    unused = sorted(set(I18N) - used_keys())
    assert not unused, f"dictionary keys never used by the page: {unused}"


@pytest.mark.parametrize("key", sorted(I18N))
def test_placeholders_match(key):
    ph = {lang: sorted(re.findall(r"\{(\w+)\}", I18N[key][lang])) for lang in LANGS}
    assert ph["en"] == ph["fr"], f"{key}: placeholders differ {ph}"


@pytest.mark.parametrize("key", sorted(I18N))
def test_proper_nouns_kept(key):
    for term in PROTECTED:
        if term in I18N[key]["en"]:
            assert term in I18N[key]["fr"], f"{key}: '{term}' must not be translated"


def test_disclaimer_wording():
    d = I18N["disclaimer"]
    assert d["en"] == "A research prototype, not a medical device. It must not be used to diagnose, screen or triage anyone."
    assert d["fr"] == ("Prototype de recherche, pas un dispositif médical. "
                       "Il ne doit pas être utilisé pour diagnostiquer, dépister ou trier des patients.")


def test_no_hard_coded_english_in_dynamic_text():
    """Text set from JavaScript goes through t(); no English sentence literal is left in the script."""
    js = script()
    js = re.sub(r"//[^\n]*", "", js)                     # comments
    literals = re.findall(r'"([^"\n]{12,})"|`([^`\n]{12,})`', js)
    prose = [a or b for a, b in literals if re.search(r"[A-Za-z]{3,} [a-z]{3,} [a-z]{3,}", a or b)]
    assert not prose, f"untranslated sentences in the script: {prose}"


def test_html_lang_and_theme_are_set_before_first_paint():
    head = HTML.split("</head>")[0]
    early = head.split("<style>")[0]
    assert 'setAttribute("data-theme"' in early and 'setAttribute("lang"' in early
    assert "prefers-color-scheme: dark" in early and "localStorage" in early and "try" in early


def test_toggles_are_labelled():
    assert re.search(r'<button[^>]*id="theme"[^>]*aria-pressed=[^>]*data-i18n-aria="ui.theme"', HTML)
    assert re.search(r'<div class="langs" role="group" data-i18n-aria="ui.lang"', HTML)
    for code, name in (("en", "English"), ("fr", "Français")):
        assert re.search(rf'data-lang="{code}" lang="{code}" aria-label="{name}" aria-pressed=', HTML)


def test_colours_come_from_theme_variables():
    """Both themes define the same variables, and no rule outside the theme blocks hard-codes a theme colour."""
    def block(sel):
        m = re.search(re.escape(sel) + r"\s*\{(.*?)\}", HTML, re.S)
        return set(re.findall(r"--([\w-]+):", m.group(1)))
    light, dark = block(':root, [data-theme="light"]'), block('[data-theme="dark"]')
    assert light == dark, f"variables only in one theme: {sorted(light ^ dark)}"
    style = re.search(r"<style>(.*?)</style>", HTML, re.S).group(1)
    rules = style.split('[data-theme="dark"] {', 1)[1].split("}", 1)[1]   # everything after the dark block
    stray = sorted(set(re.findall(r"#[0-9A-Fa-f]{6}\b", rules)) - {"#e9eef2"})  # lens status text sits on the black lens
    assert not stray, f"hard-coded colours outside the theme variables: {stray}"


LINK_HOSTS = ("https://doi.org/", "https://creativecommons.org/")   # citation links only (attribution)


def test_no_external_requests():
    """The page works fully offline: nothing is loaded from outside (fonts are bundled, no scripts, no images).
    The only outside URLs allowed are plain citation links (<a href>) for the dataset attribution."""
    anchors = set(re.findall(r'<a\s[^>]*href="(https?://[^"]+)"', HTML))
    urls = set(re.findall(r"https?://[^\s\"'<>)]+", HTML))
    loaded = sorted(urls - anchors)
    assert not loaded, f"external URLs loaded by the page: {loaded}"
    bad_links = sorted(u for u in anchors if not u.startswith(LINK_HOSTS))
    assert not bad_links, f"links outside the citation allow-list: {bad_links}"
    assert not re.search(r"<script[^>]+src=", HTML), "no external or extra script files"


def test_bundled_fonts_exist_with_licences():
    fonts = PAGE.parent / "fonts"
    refs = re.findall(r'url\("(fonts/[^"]+)"\)', HTML)
    assert len(refs) >= 4, "expected @font-face rules for Archivo and Atkinson Hyperlegible"
    for ref in refs:
        f = PAGE.parent / ref
        assert f.exists(), f"missing font file {ref}"
        assert f.read_bytes()[:4] in (b"\x00\x01\x00\x00", b"OTTO", b"wOFF", b"wOF2"), f"{ref} is not a font file"
    for lic in ("OFL-Archivo.txt", "OFL-AtkinsonHyperlegible.txt"):
        text = (fonts / lic).read_text(encoding="utf-8")
        assert "SIL Open Font License, Version 1.1" in text, f"{lic}: not the OFL 1.1 text"


def test_wide_screen_layout():
    """#46: fluid container up to 1760 px; one scale factor --s (1 below 1536 px, capped at 1.25) set before
    the first paint; a backdrop beyond the page on very wide screens; the phone rules unchanged."""
    style = re.search(r"<style>(.*?)</style>", HTML, re.S).group(1)
    page = re.search(r"\.page \{([^}]*)\}", style).group(1)
    assert "max-width: 1760px" in page and "clamp(" in page, f"fluid container expected, got: {page}"
    early = HTML.split("</head>")[0].split("<style>")[0]
    assert re.search(r'setProperty\("--s", Math\.min\(1\.25, Math\.max\(1, \(window\.innerWidth \|\| 1280\) / 1536\)\)', early), \
        "scale factor must be set in <head>, 1 up to 1536 px and capped at 1.25"
    assert style.count("var(--s, 1)") >= 30, "type and components should scale with --s"
    assert re.search(r"@media \(min-width: 1900px\) \{\s*html \{ background: var\(--edge\); \}", style)
    phone = re.search(r"@media \(max-width: 560px\) \{(.*?)\n  \}", style, re.S).group(1)
    assert ".l1 { font-size: 56px; } .l2 { font-size: 27px; } .l3 { font-size: 19px; } .l4 { font-size: 15px; } .l5 { font-size: 11.5px; }" in phone
    assert ".page { padding: 14px 18px 48px; }" in phone
