# Hand-downloaded price files

Yahoo Finance has no daily history for these three indices (checked December 2026), so download them yourself and save them here:

| Save as | Index | Country |
|---|---|---|
| `set.csv` | SET Index | Thailand |
| `psei.csv` | PSEi | Philippines |
| `vnindex.csv` | VN-Index | Vietnam |

A file here is always used in place of Yahoo, so you can also put `jkse.csv`, `sti.csv` or `klci.csv` here to override the download.

## Where to get them

**Investing.com** is the easiest source (free account needed): open the index's *Historical Data* page, set the time frame to *Daily*, set the date range, and click *Download*.

Each download stops at about **5,000 rows (roughly 20 years)**, so a full history needs two pieces. Save them without editing, named `<key>_<anything>.csv`; the loader merges every piece, sorts the rows and removes duplicate dates. For example:

| Piece | Date range to set | Save as |
|---|---|---|
| 1 | 01/01/2000 → whatever date the download ends on | `vnindex_part1.csv` |
| 2 | that end date → today | `vnindex_part2.csv` |

Overlapping a day between pieces is fine. If a hole is left between them, the cleaning report prints a WARNING with the gap's length and date.

The exchanges' own websites are another option, and are the better source to cite in your paper if they offer downloads.

## Accepted formats

Column names are matched without regard to case; `Volume` is optional.

Investing.com, as downloaded:

```
"Date","Price","Open","High","Low","Vol.","Change %"
"03/15/2024","1,390.12","1,385.00","1,395.50","1,380.25","12.34B","0.37%"
```

Plain:

```
Date,Open,High,Low,Close,Volume
2024-03-15,1385.00,1395.50,1380.25,1390.12,12340000000
```

Dates must be `YYYY-MM-DD` or `MM/DD/YYYY`. Day-first dates such as `15/03/2024` are refused on purpose: `03/04/2024` could mean either day, and a silent mix-up would ruin the volatility series.

After adding a file, run `python -m asean_risk.download set` (or `psei`, `vnindex`) to check it loads.
