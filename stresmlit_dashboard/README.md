# Wildlife strikes on aircraft — 6-minute edition (DATA 230, Group 2)

A lean version of the dashboard for presenting: 4 pages, a few clear charts each, no method notes on screen. Every page is sized to fit **one screen**
(on a 1920×1080 display press **Ctrl −** once or twice, to 80–90% zoom, so nothing needs scrolling). Runs fully offline once installed.
The detailed version (more charts, intervals, model diagnostics) is the `wildlife_dashboard_v2` folder — keep it as a back-up for questions.

## Run it

```bash
cd wildlife_dashboard_v3
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell      (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt   # needs internet once — do this before class
python -m streamlit run app.py
```

Opens at http://localhost:8501 (Python 3.11+, Streamlit 1.68+). In VS Code use the terminal, not the "Run" button.
Filters are in the left sidebar; if it is hidden, click the **»** button at the top-left.

## 6-minute talk track (every number below is what the dashboard shows)

| Time | Page | Say |
|---|---|---|
| 0:00 | **Overview** | 361,897 strikes reported 1990–2026; 233,989 were assessed and 22,385 (9.6%) damaged the aircraft — 4,530 substantially or destroyed. Reports grew about 8× (≈2,500 → ≈19,900 a year) but the damage rate fell from 19.0% (1990–94) to 5.9% (2022–26). Gulls, white-tailed deer and Canada geese cause the most damaging strikes (1,173 / 1,154 / 1,070); deer are damaging 86% of the time. |
| 0:45 | **When & where** | Strikes peak July–September (41% of reports), yet the busiest months are not the riskiest: damage rate is 17.0% in December vs 6.3% in July. On the map, click **Texas** — every page now shows Texas only (click again, or *Clear all filters*, to reset). Sacramento Intl has the most damaging strikes (495, 2.2% of all). |
| 1:45 | **What drives damage** | Size and flock size: 2.9% damaging for one small animal vs 74.1% for 11–100 large animals. En-route strikes are the most damaging phase (30.1%); strikes above 500 ft are about twice as damaging as on the ground. Click **En Route** — the other three charts re-filter. Deer, vultures and geese top the species list. |
| 3:00 | **ML results** | Tab 1: trained on strikes before 2022, tested on 63,118 strikes from 2022 on (5.9% damaging). Review the riskiest 10% and you find 58% of all damaging strikes; that group is 34% damaging, 5.8× the average. Tab 2: drag the slider or press the two presets — *Balanced* (26.2%) flags 3,674 strikes and catches 45% of the damage with 46% precision; *Catch more* (7.0%) flags 15,605 and catches 77% at 18% precision. Tab 3: species, height, animal size and aircraft model matter most; en route at 101–500 ft is the riskiest situation. Tab 4: 9 of the 10 riskiest strikes really were damaging. |
| 5:30 | Wrap-up | Damage is getting rarer but is predictable: the model ranks risk well enough to put a review team on the right strikes first. It ranks risk; it does not prove cause. |

## If someone asks

- **Damage rate** = damaging strikes ÷ strikes with a damage assessment (minor, undetermined, substantial or destroyed count as damaging; "none" counts as not damaging; unassessed strikes are left out). 2026 is a partial year.
- **Why test on 2022+?** The split is by time so the test mimics predicting the future; the damage rate was lower in the test years (5.9%) than in training (10.9%).
- **Presets:** both thresholds were set on 2019–21 validation data, never on the test strikes. *Catch more* aimed for ~80% recall and reaches 77% on this scale (the notebook's own score gives 73%, flagging 13,147 strikes).
- **Species** is a strong driver but is recorded after the strike (often from remains), and about 4 in 10 strikes have no species identified.
- The model is one of three tested (logistic regression, random forest, gradient boosting); gradient boosting was chosen on validation data.
- The map covers the 50 states + DC; territories are in the totals but not drawn. It uses built-in outlines, so it needs no internet.

## Files

```
app.py            shell: styling, header, navigation, sidebar     common.py        data loading, colours, helpers, cross-filter state
page_overview.py  page_where.py  page_drivers.py  page_ml.py      data/            strikes.parquet, us_states.json, ml/ model outputs
prepare_data.py   rebuilds data/ from the notebook outputs (only if you re-run the notebooks)
```
