# Hand-downloaded price files

Yahoo Finance has no daily history for these three indices (checked December 2026), so download them yourself and save them here:

| Save as | Index | Country |
|---|---|---|
| `set.csv` | SET Index | Thailand |
| `psei.csv` | PSEi | Philippines |
| `vnindex.csv` | VN-Index | Vietnam |

A file here is always used in place of Yahoo, so you can also put `jkse.csv`, `sti.csv` or `klci.csv` here to override the download.

## Where to get them

**Investing.com** is the easiest source: open the index's *Historical Data* page, set the time frame to *Daily*, choose the widest date range it allows, and click *Download*. You need a free account. Save the file exactly as downloaded, then rename it. Some ranges are capped, so you may need to download several pieces and paste them into one file (order and duplicates don't matter: the loader sorts the rows and removes duplicate dates).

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
