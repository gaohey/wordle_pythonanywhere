"""Fetch common word list for weighting experiment."""
import urllib.request

sources = [
    "https://gist.githubusercontent.com/cfreshman/a03ef2cba789d8cf00c08f767e0fad7b/raw/288845e1e53e44b9dcc0a33dbe3b05c9c0c18b27/wordle-answers-alphabetical.txt",
    "https://raw.githubusercontent.com/3b1b/videos/master/_2022/wordle/data/wordle-answers.txt",
    "https://gist.githubusercontent.com/cfreshman/a03ef2cba789d8cf00c08f767e0fad7b/raw/45bc9770ed32eff992b5e168dee3c2b3c0bd4b07/wordle-answers-alphabetical.txt",
    "https://gist.githubusercontent.com/cfreshman/a03ef2cba789d8cf00c08f767e0fad7b/raw/5d752e5f0702bcd2e71c4c8f2c92d5e3e8ebe8e5/wordle-answers-alphabetical.txt",
    "https://raw.githubusercontent.com/Kinkelin/WordleCompetition/main/data/official_answers.txt",
]

for url in sources:
    try:
        resp = urllib.request.urlopen(url, timeout=15)
        words = resp.read().decode().strip().split()
        if 2000 < len(words) < 3000:
            print(f"SUCCESS: {len(words)} words from {url}")
            with open("analysis/common_words.txt", "w") as f:
                f.write("\n".join(words))
            break
        else:
            print(f"Wrong size: {len(words)} words, skipping")
    except Exception as e:
        print(f"Failed: {e}")

# If all URLs failed, fall back to wordfreq
try:
    with open("analysis/common_words.txt") as f:
        words = f.read().strip().split()
    if len(words) > 1000:
        print(f"Got {len(words)} common words")
    else:
        raise FileNotFoundError("too few words")
except Exception:
    print("Fetching word frequency data...")
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "wordfreq", "-q"])
    from wordfreq import zipf_frequency
    from wordle_fast import load_words
    all_words = load_words()
    common = [w for w in all_words if zipf_frequency(w, "en") > 3.0]
    print(f"wordfreq: {len(common)} common words out of {len(all_words)}")
    with open("analysis/common_words.txt", "w") as f:
        f.write("\n".join(common))
