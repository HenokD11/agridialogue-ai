# Data audit (D2)

Run on 23 December 2026. Totals only: no farmer text. Regenerate with:

```text
python data_pipeline/audit.py --data ../data --private ../private_artifacts --out docs/data_audit.json
```

## Main findings

1. **Names appear to remain in the text.** A title followed by a word, such as "Ato" and a name, matches 227 of 2,265 review rows and 69 of 2,255 transcript rows. Nobody has read these rows, so some may be false alarms. **Do not share the release until a person has checked them.**
2. **Almost nothing is approved.** Five items can support advice: 3 expert-agreed dialogues and 2 approved field cases. The 2 field cases are interviews, not written answers, so only 3 answers are ready to use.
3. **The bench has 6 usable acceptable ranges, not 18.** The other 12 filled entries are 2 characters long.
4. **"North Shoa" is ambiguous.** 677 cases carry it, and the official list has one such zone in Amhara and one in Oromia.

## Facts in the plan, checked

| Fact | Plan | Found |
|---|---|---|
| Released cases | 5,971 | 5,971 |
| Cases in `transcripts.csv` | 1,432 (2,255 rows, about 71 hours) | 1,432 (2,255 rows, 71.1 hours) |
| Cases with Amharic text | 2,012 | 2,012 |
| Verdicts: send back, unreviewed, approve | 2,235 / 28 / 2 | 2,235 / 28 / 2 |
| Top failures: split sitting, transcript missing, too short, no probing | 2,199 / 1,476 / 578 / 439 | the same |
| Studio dialogues, usable | 361, 281 | 361, 281 |
| Usable studio dialogues with an expert answer | 7 | 7, of which only 3 are expert-agreed |
| Scenarios | 160 | 160 (4 are marked retired) |
| Bench | 65 dialogues, 20 scenarios, 554 turns | the same |
| Acceptable range filled | 18 | 18, but only 6 have more than 2 characters |
| Shared scenario IDs, bench and release | 0 | 0 |

One further figure: 109 cases have the status "accepted", but only 2 of them have a transcript. In the bot, this status means that an admin accepted the submission. It is not an expert's approval of the advice, so these cases were not counted as approved.

## Why 580 cases have Amharic text only in the reviews

They look like a later batch that never reached `transcripts.csv`. This is inferred from totals, not confirmed.

| | Only in reviews (580) | In both (1,432) |
|---|---|---|
| Wheat / maize / sorghum / teff | 40% / 27% / 25% / 8% | 21% / 8% / 35% / 35% |
| Flagged "transcript missing" | 81% | 52% |
| Flagged "too short" | 15% | 30% |

The flag "transcript missing" is set on many cases that do have text, so it was probably recorded before the text was added.

## Zones

Names were mapped to the OCHA administrative boundary list for Ethiopia (18 December 2026, CC BY-IGO). Kalu, Fogera and Gondar Zuria are woredas; the same list places them in South Wello, South Gondar and Central Gondar. The mapping is in `agridialogue_ai/zones.py`.

- 1,394 cases have no zone, and 22 more have a value that was not recognised.
- The largest are Wolayita 832, North Shewa (region not stated) 677 and South Wello 542.

## Possible identifiers left in the text

| Pattern | Transcripts | Reviews | Studio |
|---|---|---|---|
| Title then a name | 69 | 227 | 0 |
| Named kebele or woreda | 8 | 35 | 0 |
| States own name | 0 | 9 | 0 |
| Looks like a case code | 1 | 13 | 4 |
| Coordinates | 0 | 1 | 0 |
| Phone, email, social handle, long number | 0 | 0 | 0 |

Row IDs are in `private_artifacts/identifier_row_ids.json`. A pattern search misses names without a title.

## Kept out of training

All 65 bench dialogues, plus 1 studio dialogue and 1 scenario with a very similar opening (similarity 0.5 or more).

## Trust levels and folds

| Level | Items | May support advice |
|---|---|---|
| `expert_agreed` | 3 | Yes |
| `field_approved` | 2 | Yes |
| `reviewed_not_approved` | 2,235 | No |
| `unreviewed` | 3,734 | No |

Five folds, seed 20261223: 439 items in 257 groups. Similar scenarios, and studio questions built from a scenario, stay in the same fold.
