#!/usr/bin/env python3
"""
build_pattern_matrix.py — One-time script to precompute the Wordle pattern matrix.

Generates 2 chunk files (each < 100 MB for PythonAnywhere compatibility):
  - pattern_matrix_chunk0.npz  (rows 0–6599)
  - pattern_matrix_chunk1.npz  (rows 6600–13198)
  - pattern_matrix_meta.npz    (word list, shapes, version)

Usage:
    python build_pattern_matrix.py                          # auto-detect word list
    python build_pattern_matrix.py --words words.csv        # custom word list
    python build_pattern_matrix.py --force                  # rebuild even if exists
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Import the fast scoring machinery
from wordle_fast import WORD_LENGTH, PATTERN_WEIGHTS, _words_to_matrix, _pattern_codes_for_guess, load_words

# Number of chunks to split into (must satisfy: each chunk < 100 MB on disk)
NUM_CHUNKS = 2

# Chunk filenames
CHUNK_FMT = "pattern_matrix_chunk{}.npz"
META_FILENAME = "pattern_matrix_meta.npz"


def _chunk_ranges(num_rows: int, num_chunks: int) -> list[tuple[int, int]]:
    """Compute (start, end) row ranges for each chunk, splitting evenly."""
    base = num_rows // num_chunks
    extra = num_rows % num_chunks
    ranges: list[tuple[int, int]] = []
    start = 0
    for i in range(num_chunks):
        size = base + (1 if i < extra else 0)
        end = start + size
        ranges.append((start, end))
        start = end
    return ranges


def build_matrix(
    words: list[str],
    output_dir: str | Path = ".",
    force: bool = False,
    verbose: bool = True,
) -> list[Path]:
    """Build the full pattern matrix and save as chunked .npz files.

    Args:
        words: List of 5-letter words.
        output_dir: Directory to save chunk files.
        force: If True, rebuild even if chunk files already exist.
        verbose: If True, print progress.

    Returns:
        List of paths to the saved chunk files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    num_words = len(words)
    chunk_ranges = _chunk_ranges(num_words, NUM_CHUNKS)

    # Check if all chunks already exist
    all_exist = all(
        (output_dir / CHUNK_FMT.format(i)).exists()
        for i in range(NUM_CHUNKS)
    )
    meta_path = output_dir / META_FILENAME
    all_exist = all_exist and meta_path.exists()

    if all_exist and not force:
        if verbose:
            print(f"All {NUM_CHUNKS} chunk files already exist in {output_dir}/")
            print("Use --force to rebuild.")
        return [output_dir / CHUNK_FMT.format(i) for i in range(NUM_CHUNKS)]

    if verbose:
        print(f"Building pattern matrix for {num_words} words...")
        print(f"Splitting into {NUM_CHUNKS} chunks:")
        for i, (start, end) in enumerate(chunk_ranges):
            print(f"  Chunk {i}: rows {start}–{end - 1} ({end - start} guesses)")
        print()

    # Convert all words to numeric matrix once
    word_matrix = _words_to_matrix(words)

    saved_paths: list[Path] = []
    total_start = time.perf_counter()

    for chunk_idx, (start_row, end_row) in enumerate(chunk_ranges):
        chunk_size = end_row - start_row
        if verbose:
            print(f"Building chunk {chunk_idx}/{NUM_CHUNKS} ({chunk_size} guesses)...")
            chunk_start = time.perf_counter()

        # Build the chunk matrix: (chunk_size, num_words) of uint8 pattern codes
        chunk_matrix = np.empty((chunk_size, num_words), dtype=np.uint8)
        for local_idx, global_idx in enumerate(range(start_row, end_row)):
            chunk_matrix[local_idx] = _pattern_codes_for_guess(
                word_matrix[global_idx], word_matrix
            )
            if verbose and (local_idx + 1) % 500 == 0:
                elapsed = time.perf_counter() - chunk_start
                print(f"  ... {local_idx + 1}/{chunk_size} rows ({elapsed:.1f}s)")

        # Save compressed
        chunk_path = output_dir / CHUNK_FMT.format(chunk_idx)
        np.savez_compressed(chunk_path, matrix=chunk_matrix)
        saved_paths.append(chunk_path)

        if verbose:
            chunk_elapsed = time.perf_counter() - chunk_start
            file_size_mb = chunk_path.stat().st_size / (1024 * 1024)
            print(f"  Chunk {chunk_idx} done in {chunk_elapsed:.1f}s, saved as {chunk_path.name} ({file_size_mb:.1f} MB)")

    # Save metadata
    meta = {
        "words": words,
        "num_words": num_words,
        "num_chunks": NUM_CHUNKS,
        "chunk_ranges": np.array(chunk_ranges, dtype=np.int32),
        "chunk_filenames": [CHUNK_FMT.format(i) for i in range(NUM_CHUNKS)],
        "word_length": WORD_LENGTH,
        "version": 2,
    }
    np.savez_compressed(meta_path, **meta)
    saved_paths.append(meta_path)

    total_elapsed = time.perf_counter() - total_start
    if verbose:
        total_size_mb = sum(p.stat().st_size for p in saved_paths) / (1024 * 1024)
        print(f"\nTotal time: {total_elapsed:.1f}s")
        print(f"Total file size: {total_size_mb:.1f} MB across {len(saved_paths)} files")

    return saved_paths


def verify_matrix(words: list[str], matrix_dir: str | Path = ".", num_checks: int = 50) -> None:
    """Spot-check random entries against live score_guess()."""
    from wordle_fast import score_guess

    matrix_dir = Path(matrix_dir)
    chunks = []
    for i in range(NUM_CHUNKS):
        path = matrix_dir / CHUNK_FMT.format(i)
        data = np.load(path)
        chunks.append(data["matrix"])
    full_matrix = np.vstack(chunks)

    rng = np.random.default_rng(42)
    num_words = len(words)
    failures = 0

    print(f"Verifying {num_checks} random entries...")
    for _ in range(num_checks):
        guess_idx = rng.integers(0, num_words)
        answer_idx = rng.integers(0, num_words)
        stored_code = int(full_matrix[guess_idx, answer_idx])
        live_score = score_guess(words[guess_idx], words[answer_idx])
        live_code = sum(
            int(d) * w for d, w in zip(live_score, PATTERN_WEIGHTS)
        )
        if stored_code != live_code:
            print(f"  MISMATCH: guess={words[guess_idx]} answer={words[answer_idx]} "
                  f"stored={stored_code} live={live_code}")
            failures += 1

    if failures == 0:
        print(f"  All {num_checks} checks passed! ✓")
    else:
        print(f"  {failures}/{num_checks} checks FAILED ✗")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wordle pattern matrix chunks")
    parser.add_argument("--words", type=str, default=None, help="Path to word list CSV")
    parser.add_argument("--output", type=str, default=".", help="Output directory for .npz files")
    parser.add_argument("--force", action="store_true", help="Rebuild even if chunks exist")
    parser.add_argument("--verify", type=int, default=0, help="Number of spot-checks after build (0 = skip)")
    args = parser.parse_args()

    words = load_words(args.words)
    print(f"Loaded {len(words)} words")

    saved = build_matrix(words, output_dir=args.output, force=args.force)
    print(f"Saved {len(saved)} file(s)")

    if args.verify > 0:
        verify_matrix(words, matrix_dir=args.output, num_checks=args.verify)


if __name__ == "__main__":
    main()
