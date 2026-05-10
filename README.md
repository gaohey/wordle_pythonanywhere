# Wordle Solver Bot & API

An optimized Wordle solver with a Telegram bot interface and REST API, deployable on PythonAnywhere. Supports both a **classic solver** (`wordle_fast`) and a **precomputed-matrix solver** (`wordle_fast_v2`) that delivers hints in milliseconds.

---

## What It Does

- **Telegram Bot** (`flask_app.py`, `flask_app_v2.py`): Play Wordle or get solving hints via Telegram commands (`/wordle`, `/solver`, `/hint`, `/rollback`).
- **REST API** (`/get-hint/<guessAndScore>`): Returns the optimal next guess given a history of guesses and scores — designed for a Chrome extension frontend.
- **Solver Engine**: Uses information theory (entropy minimization) to find the best guess at each step. Given a set of remaining candidates, it evaluates every possible guess and picks the one that maximizes expected information gain.

---

## Solver Evolution

### `wordle.py` — Baseline (slow)

The original solver. For each candidate guess, it scores that guess against every possible answer using a Python loop — O(n²) string operations. With 13,033 words, computing one hint takes **minutes**.

### `wordle_fast.py` — Vectorized (faster)

Key optimizations:

| Technique | Speedup |
|---|---|
| **NumPy vectorization**: Scores one guess against ALL answers in a single vectorized operation instead of Python loops | ~100x per scoring pass |
| **Pattern encoding**: Converts 5-char score strings (e.g. `"01202"`) into single integers (0–242) using base-3 weights `[81,27,9,3,1]` — integer comparison is much faster than string comparison | ~3x for filtering |
| **In-memory caching**: Pattern codes for each guess are computed once and cached in a dict; subsequent lookups are O(1) | Eliminates redundant computation within a session |
| **Index-based filtering**: Maintains an integer array of viable answer indices instead of copying DataFrame subsets | ~2x for filtering |

Despite these optimizations, the **first hint** still takes **5–15 seconds** because the cache starts empty and all 13,033 guesses must be scored against all 13,033 answers (~170 million pattern evaluations).

### `wordle_fast_v2.py` — Precomputed Matrix (fastest)

The key insight: the pattern matrix (13,033 × 13,033) is **deterministic** — it never changes. So instead of computing it on-the-fly per user session, we precompute it once and load it from disk.

| Improvement | Impact |
|---|---|
| **Precomputed pattern matrix** stored as 2 compressed `.npz` chunk files (~37 MB each) | **First hint: 0.77s** (vs. 5–15s) |
| **O(1) pattern lookups** via `matrix[guess_idx]` instead of O(n) computation | **Subsequent hints: ~80ms** (vs. 0.5–2s) |
| **Global shared matrix** loaded once at server startup, shared across all users | No per-user computation cost |
| **Read-only matrix** — inherently thread-safe | No locks needed for concurrent users |

#### How the pattern matrix works

Each cell `[guess_idx, answer_idx]` contains a single `uint8` integer (0–242) encoding the Wordle score pattern for that guess/answer pair. The encoding uses base-3 positional weights:

```
Pattern "21012" → 2×81 + 1×27 + 0×9 + 1×3 + 2×1 = 194
```

The full matrix is 13,033 × 13,033 × 1 byte = **~170 MB** uncompressed. It's split into 2 chunks of ~6,500 rows each, compressed with `np.savez_compressed` to ~37 MB per file (well under PythonAnywhere's 100 MB file limit).

#### How the solver picks a guess

The solver uses **entropy minimization** (information theory):

1. For each candidate guess, compute the distribution of score patterns across all remaining possible answers
2. For each pattern bucket of size `count`, the information gain is `count × log₂(count)`
3. The **impact score** = `sum(count × log₂(count)) / total_answers` — lower is better
4. The guess with the lowest impact score (highest expected information gain) wins

Tiebreaking: prefers guesses that could still be the actual answer, then picks the one with the smallest worst-case bucket size.

---

## File Structure

```
wordle_api/
├── wordle.py                  # Original solver (slow, baseline)
├── wordle_fast.py             # Vectorized solver (faster, v1)
├── wordle_fast_v2.py          # Precomputed-matrix solver (fastest, v2)
├── flask_app.py               # Flask app using wordle_fast (v1)
├── flask_app_v2.py            # Flask app using wordle_fast_v2 (v2)
├── build_pattern_matrix.py    # One-time script to build .npz chunks
├── pattern_matrix_chunk0.npz  # Precomputed matrix — rows 0–6516
├── pattern_matrix_chunk1.npz  # Precomputed matrix — rows 6517–13032
├── pattern_matrix_meta.npz    # Metadata (word list, shapes, version)
├── validated__words.csv       # 13,033 five-letter words
├── benchmark_wordle_fast.py   # Performance benchmark
└── README.md                  # This file
```

---

## API Endpoints

### `GET /get-hint/<guessAndScore>`

Returns the single best next guess.

```
GET /get-hint/raise-00000
```

Response:
```json
{
  "hint": "ponty",
  "possible_choices": 629,
  "guess_and_score": {"raise": "00000"}
}
```

### `GET /get-hint-multi/<guessAndScore>`

Returns the top-5 guesses plus progress tracking.

```
GET /get-hint-multi/raise-12011-strew-11220
```

Response:
```json
{
  "hint": "tares",
  "possible_choices": 1,
  "guess_and_score": {"raise": "12011", "strew": "11220"},
  "top_hints": ["tares", ...],
  "progress_tracker": [32, 1]
}
```

**Format**: `<guess><score>` pairs separated by `-`. Score is a 5-digit string of `0` (grey), `1` (yellow), `2` (green).

---

## Telegram Bot Commands

| Command | Description |
|---|---|
| `/start` | Show available commands |
| `/wordle` | Start a new Wordle game (bot picks a secret word) |
| `/solver` | Start solver mode (you provide guess + score from your own game) |
| `/hint` | Get the optimal next guess |
| `/rollback` | Undo the last guess (solver mode only) |

---

## How to Deploy on PythonAnywhere

### Prerequisites

- A PythonAnywhere account (free tier works, paid has more RAM)
- Python 3.10+ environment

### Step 1: Upload files

Via PythonAnywhere's **Files** tab or `git clone`:
```
wordle_api/
├── wordle_fast_v2.py
├── flask_app_v2.py
├── build_pattern_matrix.py
├── validated__words.csv
├── pattern_matrix_chunk0.npz  (if already built)
├── pattern_matrix_chunk1.npz  (if already built)
└── pattern_matrix_meta.npz    (if already built)
```

### Step 2: Install dependencies

Open a **Bash console** on PythonAnywhere:
```bash
pip install flask numpy pandas telepot urllib3
```

### Step 3: Build the pattern matrix (one-time)

If you didn't upload the `.npz` files:
```bash
python build_pattern_matrix.py
```
This takes ~60–90 seconds and produces the 3 `.npz` files (~75 MB total).

### Step 4: Configure the web app

1. Go to the **Web** tab and create a new web app
2. Choose **Manual configuration** → **Python 3.10+**
3. Set the **source code directory** to the path containing your files
4. Set the **WSGI configuration file** to point to `flask_app_v2.py`'s `app` object

Example WSGI file (`/var/www/yourusername_pythonanywhere_com_wsgi.py`):
```python
import sys
sys.path.insert(0, '/home/yourusername/wordle_api')
from flask_app_v2 import app as application
```

### Step 5: Set up the Telegram webhook (optional)

In `flask_app_v2.py`, update the webhook URL:
```python
bot.setWebhook("https://yourusername.pythonanywhere.com/{}".format(secret), max_connections=15)
```

### Step 6: Reload

Click the **Reload** button on the Web tab. The first reload takes ~60–90 seconds (matrix builds automatically if missing). Subsequent reloads take < 1 second.

### Memory Notes

- The pattern matrix uses ~170 MB of RAM after loading
- PythonAnywhere free tier: 512 MB limit — this fits comfortably
- Each additional user session adds negligible memory (~a few KB for `answer_indices`)

---

## Performance Benchmarks

| Scenario | `wordle_fast` (v1) | `wordle_fast_v2` (v2) | Speedup |
|---|---|---|---|
| First hint (full 13k ranking) | 5–15 seconds | **0.77 seconds** | **~10–20×** |
| Subsequent hints (~100 candidates) | 0.5–2 seconds | **~80 ms** | **~10–25×** |
| Full game solve (6 turns) | 10–30 seconds | **~0.3 seconds total** | **~50–100×** |
| Matrix load at startup | N/A (computed on demand) | **~0.7 seconds** | N/A |
| New user session creation | 5–15 seconds (builds cache) | **instant** (shared matrix) | N/A |

---

## Technical Details

### Score Encoding

Wordle feedback for a 5-letter guess is a 5-character string using:
- `0` — letter not in the word (grey)
- `1` — letter in the word but wrong position (yellow)
- `2` — letter in correct position (green)

This is encoded as a base-3 integer for fast comparison:
```python
PATTERN_WEIGHTS = [81, 27, 9, 3, 1]
# "21012" → 2×81 + 1×27 + 0×9 + 1×3 + 2×1 = 194
```

### Scoring Algorithm

The `_pattern_codes_for_guess` function scores one guess against ALL answers in a single vectorized NumPy operation:

1. **Green pass**: `answer_matrix == guess_codes` — finds exact matches across all answers at once
2. **Letter frequency**: counts remaining (non-green) letters per answer
3. **Yellow pass**: checks if each non-green guess letter is available in the remaining counts
4. **Encoding**: dot product with `PATTERN_WEIGHTS` to produce integer pattern codes

### Entropy-Based Guess Selection

The solver evaluates each candidate guess by computing its expected information gain:
```
impact = Σ(count_bucket × log₂(count_bucket)) / total_answers
```
The guess with the **lowest** impact score is chosen (it splits the remaining candidates into the most balanced groups, minimizing worst-case remaining guesses).
