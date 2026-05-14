# Weighted Solver Comparison

## Setup

- **Common words**: 1,774 words with zipf frequency > 3.5 (weight = 1.0)
- **Obscure words**: 11,259 words with zipf frequency ≤ 3.5 (weight = 0.3)
- Obscure test used a random sample of 2,000 words
- Opener: SERAI (precomputed min-max optimal)
- Ranking: min-max (worst-bucket minimization primary)

## Results

### Common Words (1,774 — what real users see)

| Metric | Unweighted | Weighted | Delta |
|--------|-----------|----------|-------|
| Avg moves | 4.25 | 4.08 | **-0.17** |
| Solved ≤6 | 1770/1774 (99.8%) | **1774/1774 (100%)** | +4 |
| 2 guesses | 6 | 4 | |
| 3 guesses | 238 | 268 | +30 |
| 4 guesses | 919 | 1112 | +193 |
| 5 guesses | 529 | 369 | -160 |
| 6 guesses | 78 | 21 | -57 |
| 7+ guesses | 4 | **0** | -4 |

**Rescued words**: FILLS, KILLS, SAVES, TIGHT — all now solved in ≤6.

### Obscure Words (2,000 sample)

| Metric | Unweighted | Weighted | Delta |
|--------|-----------|----------|-------|
| Avg moves | 4.24 | 4.30 | +0.06 |
| Solved ≤6 | 1999/2000 | 1989/2000 | -10 |
| 7+ guesses | 1 | 11 | +10 |

The 11 new obscure failures are all rare/non-corpus words (TINES, LOXES, FAKES, PASES, COVED, ZAXES, COXES, ZEALS, NINES, FENTS, FAVES).

### Combined Estimate

Extrapolating to all 13,033 words:
- All ~1,774 common words solve in ≤6 (was 1,770)
- Obscure words: ~0.5% more failures expected = ~56 more out of 11,259
- Net effect: common words get full protection, obscure words take a small hit

## Conclusion

Weight = 0.3 for obscure words is an effective bias. The solver prioritizes splitting common-word clusters, eliminating the last few common-word failures. The cost is modest — ~10 extra obscure-word failures per 2,000 obscure words, all on rare/non-corpus words that real users won't encounter.
