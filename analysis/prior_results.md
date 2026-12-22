# Likelihood-weighted solver vs. min-max

The min-max solver treated all 13,033 words as equally likely and broke ties
alphabetically, so DOVEN and DOYEN were always suggested before DOZEN. The API also
recorded every score as `00000`, so it never tried a non-candidate word to split up
look-alikes (_ATCH, _OUND, ...).

## Real NYT answers, 2021-06-19 to 2026-12-21

Openers are the three the Chrome add-in picks from at random.

| Opener | Old lost | Old average* | New lost | New average (wins) |
|---|---|---|---|---|
| TARSE | 87 / 1,978 | 4.32 | 1 / 2,012 | 3.49 |
| RAISE | 98 / 1,978 | 4.36 | 2 / 2,012 | 3.55 |
| ARISE | 102 / 1,978 | 4.35 | 1 / 2,012 | 3.56 |

The old solver was run once per distinct answer; the new one once per puzzle date.
*Old average includes lost games, counted at the guess they would have finished on.
Remaining losses: GOFER (all three), PRATE (RAISE).

90 of the 2,012 answers are not in the original answer list behind `word_priors.csv`.
Reproduce with `replay_history.py`.

## Choices (2,309 original answers, opener RAISE unless noted)

| Variant | Average | Lost |
|---|---|---|
| Any word as a splitter | 3.50 | 0 |
| Splitters limited to familiar words (zipf >= 3), used | 3.53 | 0 |
| Same, opener SLATE, used as our own opener | 3.48 | 0 |
| Word frequency only, no answer list | 3.66 | 2 |
| Hard mode (`?hard=1`) | 3.59 | 13 |
