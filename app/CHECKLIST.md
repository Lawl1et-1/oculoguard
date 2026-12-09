# Shift Lab page: manual check list

Run the demo (`python app/demo.py --exp baseline_r50`, then open http://127.0.0.1:7861) and check what the
static tests in `tests/test_demo_i18n.py` cannot see. Repeat for **light / dark × EN / FR** at a desktop
width and at a phone width (about 375 px, e.g. the browser's device toolbar).

**Theme**
- [ ] With nothing saved, the page follows the system light/dark setting, and changes live when the system setting changes.
- [ ] Clicking the moon/sun button switches the theme instantly. A reload keeps the choice, and there is no flash of the other theme.
- [ ] Fundus thumbnails, the eyepiece photo, "What the models see" and the Grad-CAM "Evidence" view look the same in both themes.
- [ ] The selected thumbnail is clearly marked (orange ring, plus a glow in dark mode).
- [ ] Ruler, threshold marker, grade line and the "how unusual" strip plots are readable in both themes.
- [ ] The upload circle, slider thumbs, the reset link and the disclaimer bar are visible in both themes.

**Language**
- [ ] With nothing saved, a browser set to French opens in French; any other language opens in English.
- [ ] EN | FR switches every text without a reload: headline chart, intro, disclaimer, tray, slider labels and values, view notes, the reading, grades, the "how unusual" block, warnings, footer, tooltips, image alt texts and error messages.
- [ ] `<html lang>` changes (DevTools → Elements), and the choice survives a reload.
- [ ] French numbers use a decimal comma and `90 %`.
- [ ] APTOS, IDRiD, EyePACS, Grad-CAM, ResNet50 and OculoGuard are unchanged.
- [ ] The headline chart never wraps or overflows, and each line is smaller than the one above, in both languages and at both widths.

**Keyboard and screen reader**
- [ ] Tab reaches the theme button first, then EN, then FR. Enter/Space activate them, and the focus ring is visible in both themes.
- [ ] A screen reader announces "Dark theme, toggle button, pressed / not pressed" and "English / Français, toggle button".

**Privacy**
- [ ] DevTools → Network: every request goes to 127.0.0.1 (page, /fonts, /api), none elsewhere. With the network cable or Wi-Fi off, the page still renders in Archivo and Atkinson Hyperlegible. Uploading a photo sends it only to `/api/upload` on 127.0.0.1.

**Errors**
- [ ] Uploading a non-image file shows the upload error in the current language, and switching language re-translates it.

**Static preview (`docs/`)**
- [ ] `python -m http.server -d docs`, then open http://127.0.0.1:8000. The disclaimer is at the top, there are 5 IDRiD photos, and there is no upload. The intro says readings were made in advance. One small "Static preview" line sits below the footer, and "More info" expands and collapses it by mouse and keyboard.
- [ ] Each slider snaps to 5 positions, and moving one resets the others. The readings change, and the Photo / "What the models see" / Evidence views all open with a click.
- [ ] The IDRiD credit (with DOI links and CC BY 4.0) is at the bottom, in both languages.
- [ ] DevTools → Network: every request goes to the same folder.
- [ ] After editing `app/static/index.html`, run `python scripts/build_static_preview.py --page-only`; otherwise `test_static_preview.py` fails.
