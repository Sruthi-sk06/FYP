# MOVENTRA - what changed in this version

Run from the project root, as before:

    python -m streamlit run "module 3/dashboard.py"

## 1. Physiotherapist Consultation (new page)
- `module 3/pages/2_Physiotherapist_Consultation.py` appears automatically in the sidebar.
- Tabs: Our Physiotherapists / Request Appointment / My Requests.
- Physiotherapist details are read from `module 3/physiotherapists.csv`.
  The three profiles shipped are SAMPLE data (`is_sample_data = YES`) - replace them with real details.
- Requests are saved to `module 3/appointment_requests.csv` with status `Pending`
  (edit the status in the CSV to `Confirmed` / `Declined` after contacting the patient).
- The Patient ID is checked against `module 1/patient_profiles.csv` (MOV-xxxx IDs) and
  `module 3/patient_progress.csv`, so the same Patient ID is used everywhere.

## 2. Patient Feedback graphs
- New "Performance Across Sessions" section at the top of the Patient Feedback page:
  score per game, accuracy comparison for all three games, a game summary table,
  and one tab per game (score, accuracy, activity time).
- Sessions where a game was not played are left out instead of plotted as zero.
- All existing feedback content is kept below it ("Review a Single Session").
- Uses Altair, which is installed together with Streamlit (no extra package).

## 3. Dashboard styling
- `module 3/theme.py` - shared CSS (banner title, cards, metric tiles, tabs, buttons, forms).
  Applied to the Dashboard, Patient Registration and Physiotherapist pages.
- `.streamlit/config.toml` (project root, plus a copy in `module 3/.streamlit/`) - base theme colours.
- Accessibility: large text and buttons, high-contrast colours, visible keyboard focus,
  colour-blind-friendly graph colours with different marker shapes.

## Small fixes
- The session / game selectors on the Patient Feedback page are now keyed per patient, which
  prevents a stale-selection error when switching between patients.
- The two "Distance Moved" inputs on the Add Session page now have unique keys (newer Streamlit versions
  stop with a duplicate-widget error otherwise). Saved data is unchanged.

Unchanged: all game files (`module 1`, `module 2`), `models/`, `dashboard1.py`, and all existing CSV data.
