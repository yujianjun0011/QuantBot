# live-data

Results of the scheduled SG bank live update (`.github/workflows/sg-banks-live.yml` on `master`).
Written by GitHub Actions; do not edit by hand.

- `latest.html` — most recent dashboard (download and open in a browser)
- `archive/` — Friday snapshots: `sg_banks_signal_dashboard_<week>_<kind>.html`
- `signal_log.csv` — append-only weekly record, one row per (week, ticker, kind).
  Kinds: `intraday` (Fri 16:40 SGT estimate), `close` (Fri 18:00 SGT final),
  `close_fix` (data-corrected rerun), `close_late` (missed week, logged afterwards).

Seeded from the local `signal_log` table on 2026-11-26.

Research output only, not investment advice.
