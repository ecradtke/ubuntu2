# Nightly batch reports

`run_reports.py` runs every enabled report in `reports.json`, in order. The systemd timer `k13-reports.timer`
(`./scripts/install-reports.sh`) starts it at 00:00 in `REPORT_TZ`, so each report covers the day that just ended.

For each report it:
1. takes every article in Qdrant whose `group` (the FreshRSS folder, e.g. `TechNews`) matches and whose
   `published_at` falls in the window. `yesterday` means 00:00:00 to 23:59:59 in `REPORT_TZ` (default `America/Chicago`).
   If there are more than `max_articles`, it keeps the ones most relevant to the prompt (embedding search inside the same filter);
2. sends them with the prompt to the local chat model (`/api/chat` on port 11434);
3. adds the real source links, then saves `K13_DATA_DIR/reports/<date>/<id>.md` and `.json`, and writes
   the document `<date>_<id>` to Firestore database `eve42`, collection `k13_reports` (a rerun overwrites it).

## Adding a report
Add an object to the `reports` list:

Current reports: `ai_headlines` (group `TechNews`), `mn_headlines` (group `Minnesota`) and `gas_prices`
("Gas Prices: A 3 Topic Synopsis", every group, articles that mention both `gas` and `prices`).

| Key | Required | Meaning |
|---|---|---|
| `id` | yes | File and Firestore document name, e.g. `ai_headlines` |
| `prompt` | yes | What to ask the model |
| `title` | | Heading of the report |
| `group` | | FreshRSS category to filter on (`./scripts/k13ctl.sh reports --groups` lists them) |
| `feed` | | Also filter on one feed title |
| `keywords` | | List of words the title or text must mention, e.g. `["gas", "prices"]`. Case-insensitive, word starts: `gas` also matches `gasoline`, `prices` also matches `price` |
| `keyword_match` | | `all` (default, every keyword) or `any` (at least one) |
| `window` | | `yesterday` (default) or `today` |
| `max_articles` | | Default 40 |
| `chars_per_article` | | Characters of each article sent to the model, default 600 |
| `search_query` | | Text used to rank articles when there are too many (default: the prompt) |
| `format` | | Extra formatting instructions appended to the prompt |
| `template` | | Name of a file in `reports/templates` (without `.txt.j2`). The model returns headline + summary items as JSON (checked with Pydantic) and the report is laid out by that Jinja2 file instead of the default Markdown. Used by `ai_headlines` and `mn_headlines` (`headlines`) and `gas_prices` (`topics`) |
| `headings` | | With `template`: the exact section headings, in order. The model writes one summary for each; an answer that misses one is asked for again |
| `enabled` | | `false` skips it in the nightly run |

## Templates
`templates/headlines.txt.j2` lays out the AI and Minnesota reports as

```
Headline1
Summary

Headline2
Summary
```

`templates/topics.txt.j2` lays out the gas report with the report's `title` and its fixed `headings`:

```
Gas Prices: A 3 Topic Synopsis

Public Sentiment
Summary

News Narrative
Summary

Price Changes
Summary
```

Edit these files to change the layout; each item has `item.headline` and `item.summary`. The `.md` file then holds
exactly that text, and the `.json` file and Firestore keep the `items` and `sources` lists. If the model's answer
is not valid JSON, it is asked once more, and after that the report is saved in the default format.
Reports without `template` use the default Markdown format, with inline citations and a source list.

## Commands
```
./scripts/k13ctl.sh reports --groups                     categories in Qdrant, with article counts
./scripts/k13ctl.sh reports --dry-run                    window + articles, no LLM, nothing saved
./scripts/k13ctl.sh reports --no-firestore               full run, local files only
./scripts/k13ctl.sh reports                              full run (what the timer does)
./scripts/k13ctl.sh reports --report ai_headlines --date 2026-12-01
.venv/bin/pip install pytest && .venv/bin/python -m pytest reports/tests -q     offline tests
```
Log of the scheduled runs: `./scripts/k13ctl.sh logs reports`. Next run: `systemctl list-timers k13-reports.timer`.

Firestore needs Application Default Credentials for the user that runs the services:
`gcloud auth application-default login` (add `--no-launch-browser` over SSH).
