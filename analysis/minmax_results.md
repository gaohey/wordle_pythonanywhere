# Min-Max Solver Results (vs Original Entropy Solver)

## Summary

| Metric | Entropy (RAISE) | Min-Max (SERAI) | Change |
|--------|----------------|-----------------|--------|
| Solved in ≤6 | 12,736 (97.72%) | 12,803 (98.24%) | +67 words |
| Failures (7 moves) | 297 (2.28%) | 230 (1.76%) | -23% |
| Avg moves | ~4.21 | ~4.22 | negligible |
| Opener | RAISE | SERAI | same letters, better order |

## Opener Comparison

SERAI and RAISE use the same 5 letters (S, E, R, A, I) but SERAI's positional arrangement produces a better worst-case split:
- SERAI largest bucket: 714 words
- RAISE largest bucket: 878 words (-19%)

## Distribution Comparison

| Guesses | Entropy | Min-Max |
|---------|---------|---------|
| 1 | 1 (0.0%) | 1 (0.0%) |
| 2 | 131 (1.0%) | 139 (1.1%) |
| 3 | 1,956 (15.0%) | 1,777 (13.6%) |
| 4 | 6,075 (46.6%) | 6,060 (46.5%) |
| 5 | 3,361 (25.8%) | 3,508 (26.9%) |
| 6 | 1,212 (9.3%) | 1,318 (10.1%) |
| 7 | 297 (2.3%) | 230 (1.8%) |

## Remaining 230 Failures

Pattern families that still cause trouble:
- _A_ED past tense (BAYED, CAVED, DATED, LAZED, MAZED, etc.)
- _O_ED past tense (BOKED, BOXED, COXED, HOKED, etc.) 
- J- initial words (JAKER, JOKER, JILLS, JUMPS, etc.)
- _O_ES plurals (DOZES, GOXES, HOXES, LOXES, etc.)
- Words ending in -S with obscure roots (WASPS, YAUDS, ZEXES, etc.)
- Duplicate letter words (FUZZY, GOLLY, JAZZY, etc.)
