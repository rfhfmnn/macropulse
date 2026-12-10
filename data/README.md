# Sample Economic News Fixtures (`data/`)

This directory contains original, synthetic plain-text (`.txt`) economic news files designed to simulate messy copy-pasted web articles for local development and testing of `macropulse`.

| File | Language | Scenario | Key Testing Focus |
| :--- | :--- | :--- | :--- |
| `01_inflation_report.txt` | Spanish | CPI / inflation report | Concrete numeric figures, percentages, dates, UTF-8 accents, named institutions (`INE`, `BCE`, `Ministerio de Economía`), inline ads, and related-article links. |
| `02_central_bank_rate.txt` | English | Central bank interest rate decision | Policy rate target range, basis-point moves, named officials (`Elena Morales`, `David Park`), market sentiment cues, and newsletter/ad boilerplate. |
| `03_gdp_labor_outlook.txt` | Spanish | Quarterly GDP & employment report | Multiple macro indicators (GDP YoY/QoQ, unemployment rate, jobs added), sector contrast, and embedded "Te puede interesar" / app-promo noise. |
| `04_messy_incomplete_snippet.txt` | English | Noisy & incomplete paywalled snippet | Edge cases: heavy cookie banners, duplicated nav menus, missing publication date, ambiguous/partial figures, paywall truncation, and distracting numbers in "Most Read" / ad blocks. |
