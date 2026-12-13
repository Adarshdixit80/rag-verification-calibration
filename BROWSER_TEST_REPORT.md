# Automated Browser Test Report — VeriRAG

**Date**: 2026-12-13  
**Tool**: Playwright-managed Chromium (`160.0.8195.19`, independent of user Chrome session)  
**Target URL**: `http://127.0.0.1:5173` (proxying `/api` to `http://127.0.0.1:8000`)  
**Screenshots Directory**: `docs/screenshots/`  

---

## Summary Results
- **Routes Checked**: `12 / 12`
- **Screenshots Captured**: `18` (Desktop `1440×900` Light/Dark, Laptop `1366×768`, Mobile `390×844` + menu drawer, interactive states)
- **Console Errors**: **`0`**
- **Page / Uncaught Errors**: **`0`**
- **Failed Network Requests (4xx/5xx)**: **`0`**

## Interactive Tests
| Test | Result | Details |
|---|---|---|
| Live Verification honest fallback | **PASS** | Loads research example, clicks Verify Summary, displays honest `Live Inference Unavailable` banner (no fake prediction) |
| Evidence Playground Run All 10 Conditions | **PASS** | Runs all 10 conditions via exact `src/perturbations.py` engine and renders interactive 10-condition table + chart + CSV/JSON download |
| Archived PNG figures loaded | **PASS** | All 3 unmodified PNGs loaded cleanly (`2250px`, `2700px`, `3750px` natural widths) |
| Faculty Research Demo modal | **PASS** | Opens 10-step guided modal from top header `"Start Research Demo"` button |
| Dark mode toggle | **PASS** | Switches cleanly and captured in `01_overview_desktop_dark.png` |
| Mobile responsive drawer (`390×844`) | **PASS** | Opens/closes cleanly in `01_overview_mobile_menu.png` |

## Screenshots Captured
1. `01_overview_desktop_light.png`
2. `01_overview_desktop_dark.png`
3. `01_overview_laptop_1366x768.png`
4. `01_overview_mobile_390x844.png`
5. `01_overview_mobile_menu.png`
6. `02_live_verification_desktop_light.png`
7. `03_evidence_playground_desktop_light.png`
8. `03_evidence_playground_all10.png`
9. `04_calibration_lab_desktop_light.png`
10. `05_reliability_analysis_desktop_light.png`
11. `06_model_comparison_desktop_light.png`
12. `07_selective_prediction_desktop_light.png`
13. `08_experiment_results_desktop_light.png`
14. `09_prediction_history_desktop_light.png`
15. `10_research_paper_desktop_light.png`
16. `11_about_desktop_light.png`
17. `12_settings_desktop_light.png`
18. `13_faculty_demo_modal.png`
