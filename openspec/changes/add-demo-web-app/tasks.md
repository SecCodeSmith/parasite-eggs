# Tasks

Owners: `tester` writes failing tests from contract.md (red), `implementer` makes them green without changing a test, the leader owns `__main__.py`, `pyproject.toml`, real runs and the red team. Every task ends with a verify line.

## 1. Tests first (tester)

- [x] 1.1 `tests/test_webapp.py` for every scenario in `specs/demo-web-app/spec.md` and contract sections 1, 2 and 5; `tests/test_xai.py` updated for the two public names. Verify `pytest tests/test_webapp.py` fails because `parasite_eggs.webapp` does not exist, not because of test errors.

## 2. Implementation (implementer)

- [x] 2.1 xai renames (contract 0). Verify `pytest tests/test_xai.py` is green and `grep -rn "_occlusion_heatmap\|_gradcam_heatmap" src tests` finds nothing.
- [x] 2.2 `src/parasite_eggs/webapp.py` and `src/parasite_eggs/web/{index.html,app.js,app.css}`. Verify `pytest tests/test_webapp.py` is green.

## 3. Leader

- [x] 3.1 `serve` in `__main__.py` and package data in `pyproject.toml`. Verify `python -m parasite_eggs serve --help`.
- [x] 3.2 Full suite with coverage gate 85 %. Verify every test is green. (done 2026-12-19: 825 passed, total coverage 95.37 %)
- [x] 3.3 Real run: start the app with the pretrained YOLO and the ResNet baseline, call `/api/info`, `/api/predict` and `/api/explain` on a test sample, and check a page screenshot or response. (done 2026-12-19 on port 8765: info 22 samples on the RTX 4070; predict of sample 0 = Ascaris 0.935, baseline Ascaris 1.00; explain 3.0 s, both overlays 1024x768 on the egg)
- [-] 3.4 Red team: `red-team-injection`, `red-team-authz`, `red-team-abuse`. Verify no high or critical finding stays open. (SKIPPED by the owner on 2026-12-19: "skip red team, that won't be published". The app stays local-only; the implementer's one opus reviewer found no high or critical issue. Run the red team before the app is ever exposed beyond 127.0.0.1.)
- [x] 3.5 README section "Demo web app". Verify the command in it was run. (done; owner asked for a YOLO-only demo, so the README command has no --baseline)
