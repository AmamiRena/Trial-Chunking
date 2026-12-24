# Study Feed

Study for an exam, with a book or for a topic, on this computer. There is no account, and it works without the internet. Help from an online model comes in step 6 and stays off until you enter a key. The [implementation plan](../universal-study-plan-v2/implementation-plan.md) describes all steps.

**Now:** step 1, the first screen. You can choose an exam, a book or a topic, set a date, and keep your goals. The app stores your files, but can't open them for reading yet. That comes with step 2.

## Set up

Needs Python 3.12, Node.js 20.19 or later, and the internet. Run it again after an update. All commands on this page are for the folder `study-feed`.

```bash
./setup.sh
```

## Start

```bash
.venv/bin/study-feed start
```

The app opens in your browser. Ctrl+C in the Terminal stops it. `--port` takes another port, `--no-browser` leaves the browser closed.

## Test

```bash
.venv/bin/python -m pytest
```

```bash
npm --prefix web test
```

The second command builds the screens and opens them in the installed Google Chrome, invisibly and apart from your own windows. Both work while the app is running, and neither touches your own data.

## Folders

| Folder | Contents |
|---|---|
| `server/app/domain/` | The records: goals, materials, activities, exam profiles. What doesn't fit is refused with the name of the field |
| `server/app/` | The server and the command `study-feed` |
| `server/tests/` | Tests, with made-up data in `fixtures/` |
| `web/` | The screens, and the browser test in `e2e/` |
| `profiles/` | Facts about exams, one file per edition |
| `../study-data/` | Your data. Git ignores it |

**Adding an edition of an exam:** copy a file in `profiles/`, name it like its `id`, and change the facts, `source` and `checked_on`. Name in `to_confirm` what you couldn't find on an official page. The app doesn't start with wrong facts, and says which field to correct. Write only facts into these files: the wording of learning outcomes belongs to SOA, CFA Institute and AICPA.
