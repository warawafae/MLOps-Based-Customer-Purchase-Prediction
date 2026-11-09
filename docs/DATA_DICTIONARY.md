# Data dictionary

**Source:** UCI *Online Shoppers Purchasing Intention* dataset (CC BY 4.0). One row is one browsing session of an online shop.
**Size:** 12,330 rows and 18 columns, no missing values, 125 exact duplicate rows (removed by `prepare`, which leaves 12,205 rows).
**Target:** `Revenue`, true for about 15.5% of the raw sessions (15.6% after duplicate removal), so the classes are imbalanced.
**File:** `data/raw/online_shoppers.csv`, versioned with DVC (`data/raw/online_shoppers.csv.dvc` holds its fingerprint).

Validation rules are applied by `src/data/validate.py`; treatments come from the `preprocessing` section of `params.yaml`.

## Pages visited and time spent

| Column | Meaning | Type and values in the data | Validation | Treatment |
|---|---|---|---|---|
| `Administrative` | Account pages visited (login, profile, settings) | integer, 0 to 27, median 1 | numeric, not negative | scaling |
| `Administrative_Duration` | Seconds spent on those pages | decimal, 0 to 3,399, mean 81 | numeric, not negative | `log1p`, then scaling |
| `Informational` | Information pages visited (about, contact, help) | integer, 0 to 24, median 0 | numeric, not negative | scaling |
| `Informational_Duration` | Seconds spent on those pages | decimal, 0 to 2,549, mean 34 | numeric, not negative | `log1p`, then scaling |
| `ProductRelated` | Product pages visited | integer, 0 to 705, median 18 | numeric, not negative | `log1p`, then scaling |
| `ProductRelated_Duration` | Seconds spent on product pages | decimal, 0 to 63,974, median 599 | numeric, not negative | `log1p`, then scaling |

## Quality indicators of the session (computed by the analytics tool)

| Column | Meaning | Type and values in the data | Validation | Treatment |
|---|---|---|---|---|
| `BounceRates` | Share of visitors who entered through a page and left without any other action (average over the pages seen) | decimal, 0 to 0.20, median 0 | numeric, between 0 and 1 | scaling |
| `ExitRates` | Share of views of a page that were the last of the session (average over the pages seen) | decimal, 0 to 0.20, median 0.03 | numeric, between 0 and 1 | scaling |
| `PageValues` | Average value of the pages seen before a transaction: an indicator of pages that lead to a purchase | decimal, 0 to 362, equal to 0 in 78% of sessions | numeric, not negative | `log1p`, then scaling |

## Calendar

| Column | Meaning | Type and values in the data | Validation | Treatment |
|---|---|---|---|---|
| `SpecialDay` | Closeness of the visit to a commercial date (Valentine's Day, Mother's Day), from 0 (far) to 1 (close) | decimal, 6 values from 0 to 1, equal to 0 in 90% of sessions | numeric, between 0 and 1 | scaling |
| `Month` | Month of the visit | text, 10 distinct months | one of the 12 month names (`June` is spelled out, the others are abbreviated) | one-hot encoding |
| `Weekend` | Whether the visit took place on a weekend | true/false, 23% true | boolean | kept as 0/1 |

## Visitor and technical context

| Column | Meaning | Type and values in the data | Validation | Treatment |
|---|---|---|---|---|
| `VisitorType` | `Returning_Visitor`, `New_Visitor` or `Other` | text, 86% returning, 14% new, 85 sessions `Other` | one of the three values | one-hot encoding |
| `OperatingSystems` | Operating system, **anonymized code** (meaning not provided) | integer code, 8 values | numeric | one-hot encoding |
| `Browser` | Browser, anonymized code | integer code, 13 values | numeric | one-hot encoding |
| `Region` | Geographic region, anonymized code | integer code, 9 values | numeric | one-hot encoding |
| `TrafficType` | Source of the traffic, anonymized code | integer code, 20 values | numeric | one-hot encoding |

## Target

| Column | Meaning | Type and values in the data | Validation | Treatment |
|---|---|---|---|---|
| `Revenue` | Whether the session ended with a purchase | true/false, about 15.5% true | boolean, positive rate between 5% and 40% | converted to 0/1, not transformed |

## Things to know about this dataset

- **Categories rare in the data are grouped** by the encoder (frequency under 1%), and values never seen in training do not crash the model.
- **The four code columns are categories, not quantities.** Browser 4 is not "twice" browser 2, so they are encoded, not scaled.
- **`PageValues` dominates.** In the raw data the purchase rate is about 56% when it is above 0 and 3.9% when it is 0. It is computed from pages linked to transactions, so it sits close to the answer. A broken analytics tag that sets it to 0 is the "degraded" scenario of the monitoring.
- **Visitors and seasons matter.** In the raw data new visitors buy more often (24.9%) than returning visitors (13.9%), and November is the best month (25.4% of sessions end in a purchase, against 1.6% in February).
- **January and April never appear.** The API accepts all twelve months, and the encoder handles a month it did not see in training.
