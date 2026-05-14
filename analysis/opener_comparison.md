# Opener Comparison: Min-Max vs Entropy

All 13,033 dictionary words evaluated as openers. Each opener's score patterns against all possible answers were computed from the precomputed pattern matrix.

## Results

| Opener | Worst-Case Remaining | Avg Remaining | Letters |
|--------|---------------------|---------------|---------|
| **SERAI** | **714** | **316.7** | S,E,R,A,I |
| SOARE | 786 | 305.9 | S,O,A,R,E |
| SALET | 876 | 335.6 | S,A,L,E,T |
| SLATE | 876 | 389.2 | S,L,A,T,E |
| RAISE | 878 | 344.6 | R,A,I,S,E |
| TARSE | 1026 | 377.6 | T,A,R,S,E |
| ROATE | 1147 | 433.2 | R,O,A,T,E |
| TRACE | 1562 | 616.7 | T,R,A,C,E |
| CRATE | 1562 | 608.6 | C,R,A,T,E |
| CRANE | 1576 | 617.6 | C,R,A,N,E |
| ADIEU | 1728 | 675.0 | A,D,I,E,U |

## Why SERAI?

SERAI and RAISE use the same 5 letters (S, E, R, A, I) but in different positions. SERAI's arrangement produces a more balanced distribution of score patterns across the answer space:
- S in position 1 (common starting letter)
- E in position 2 (common second position)
- R in position 3 (common third position)
- A in position 4
- I in position 5

This splits the 13,033 answers into 243 buckets (one per possible score pattern). The largest bucket for SERAI is 714 words — meaning after guessing SERAI and seeing any score, there are at most 714 candidates left. For RAISE, the worst case is 878.

## Methodology

Min-max ranking: sorts guesses by `(worst_bucket ASC, answer_penalty ASC, impact ASC)` where:
- `worst_bucket` = size of largest remaining group after this guess
- `answer_penalty` = 0 if the guess could be the answer, 1 otherwise
- `impact` = entropy score (tiebreaker)
