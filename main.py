"""
Entropy-based Wordle solver.

Each turn it picks the guess with the highest expected information (Shannon
entropy) over the words that are still possible, then filters the word list
with the feedback. Uses the normal Wordle rules.

    python main.py                  # help with a real game: type in the colors
    python main.py --answer crane   # let it play a word by itself
    python main.py --bench 50       # average guesses over 50 random words
"""

import argparse
import json
import os
import random
import time

import numpy as np
import requests

WORDS_MIRROR_URL = "https://raw.githubusercontent.com/raun/Scrabble/master/words.txt"

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".wordle_cache")
WORDS_CACHE = os.path.join(CACHE_DIR, "words.json")
OPENER_CACHE = os.path.join(CACHE_DIR, "opener.json")

ABSENT, PRESENT, CORRECT = 0, 1, 2
RESULT_CODES = {"absent": ABSENT, "present": PRESENT, "correct": CORRECT}
SQUARES = {ABSENT: "\u2B1C", PRESENT: "\U0001F7E8", CORRECT: "\U0001F7E9"}

# only used if NLTK, the cache and the mirror all fail
FALLBACK_WORDS = [
    "crane", "slate", "trace", "adieu", "audio", "roate", "irate", "arise",
    "raise", "stare", "spine", "clout", "mount", "print", "glory", "brave",
    "child", "world", "sound", "storm", "plant", "grape", "house", "mouse",
    "light", "night", "fight", "sight", "might", "tight", "brick", "trick",
    "stick", "click", "quick", "block", "clock", "flock", "shock", "stock",
    "smart", "start", "chart", "heart", "learn", "yearn", "early", "wrong",
    "sword", "swore", "score", "store", "stone", "shone", "phone", "prone",
    "drone", "crone", "throw", "grown", "known", "shown", "flown", "brown",
    "crown", "frown", "drown", "sleep", "sweep", "sheep", "steep", "creep",
    "green", "queen", "seven", "sixty", "forty", "eight", "ninth", "tenth",
    "first", "third", "fifth", "sixth", "media", "radio",
]


# ---------- http ----------

def get(url, params=None, tries=3):
    """GET with a few retries. Returns None if every try fails."""
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=10)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        if i < tries - 1:
            time.sleep(1.5 ** (i + 1))
    print(f"[warn] {url} failed after {tries} tries")
    return None


# ---------- word list ----------

def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def save_json(path, data):
    os.makedirs(CACHE_DIR, exist_ok=True)
    try:
        with open(path, "w") as f:
            json.dump(data, f)
    except OSError:
        pass


def nltk_words(length):
    try:
        import nltk
        from nltk.corpus import words
        try:
            all_words = words.words()
        except LookupError:
            nltk.download("words", quiet=True)
            all_words = words.words()
    except Exception:
        return []
    return sorted({w.lower() for w in all_words if len(w) == length and w.isalpha()})


def load_words(length):
    """NLTK first, then the local cache, then a GitHub word list, then FALLBACK_WORDS."""
    words = nltk_words(length)
    if words:
        print(f"[dict] {len(words)} words from NLTK")
        save_json(WORDS_CACHE, words)
        return words

    words = load_json(WORDS_CACHE)
    if words:
        print(f"[dict] {len(words)} words from cache")
        return words

    r = get(WORDS_MIRROR_URL)
    if r is not None:
        words = sorted({w.strip().lower() for w in r.text.splitlines()
                        if len(w.strip()) == length and w.strip().isalpha()})
        if words:
            print(f"[dict] {len(words)} words from GitHub mirror")
            save_json(WORDS_CACHE, words)
            return words

    print("[warn] using the small built-in word list")
    return [w for w in FALLBACK_WORDS if len(w) == length]


# ---------- feedback patterns ----------

def to_array(words):
    """(n, L) array of letter codes, so patterns can be computed with numpy."""
    return np.array([[ord(c) for c in w] for w in words], dtype=np.int8)


def patterns(guess, answers):
    """
    Feedback for `guess` against every row of `answers`, as base-3 ints
    (0 = absent, 1 = present, 2 = correct, first letter most significant).

    Normal Wordle rules for repeated letters: greens are taken first, then
    yellows left to right, and only while the answer still has an unused copy
    of that letter. So guessing "speed" against "abide" gives one yellow e,
    not two.
    """
    n, length = answers.shape
    g = np.array([ord(c) for c in guess], dtype=np.int8)

    green = answers == g
    pat = np.where(green, CORRECT, ABSENT).astype(np.int64)

    # how many of each letter are left in each answer after the greens
    letters = answers - ord("a")
    left = np.zeros((n, 26), dtype=np.int8)
    rows = np.arange(n)
    for i in range(length):
        np.add.at(left, (rows[~green[:, i]], letters[~green[:, i], i]), 1)

    for i in range(length):
        k = g[i] - ord("a")
        yellow = ~green[:, i] & (left[:, k] > 0)
        pat[yellow, i] = PRESENT
        left[yellow, k] -= 1

    powers = 3 ** np.arange(length - 1, -1, -1)
    return pat @ powers


def to_code(digits):
    code = 0
    for d in digits:
        code = code * 3 + d
    return code


def show(code, length):
    digits = []
    for _ in range(length):
        digits.append(code % 3)
        code //= 3
    return "".join(SQUARES[d] for d in reversed(digits))


# ---------- solver ----------

def entropy(guess, cand_arr):
    counts = np.bincount(patterns(guess, cand_arr))
    p = counts[counts > 0] / len(cand_arr)
    return float(-(p * np.log2(p)).sum())


def best_guess(pool, candidates, used, quiet=False):
    """Guess from `pool` that splits `candidates` the most evenly."""
    if len(candidates) == 1:
        return candidates[0], 0.0

    cand_arr = to_array(candidates)
    best, best_h = None, -1.0
    options = [w for w in pool if w not in used]
    for i, w in enumerate(options, 1):
        h = entropy(w, cand_arr)
        if h > best_h:
            best, best_h = w, h
        if i % 2000 == 0 and not quiet:
            print(f"    {i}/{len(options)} checked, best so far {best} ({best_h:.3f} bits)")
    return best, best_h


def filter_words(candidates, guess, code):
    """Keep only words that would have given the same feedback."""
    codes = patterns(guess, to_array(candidates))
    return [w for w, c in zip(candidates, codes) if c == code]


# ---------- feedback ----------

def ask_feedback(guess, length):
    """For a real game: type the colors you got, g = green, y = yellow, b = gray."""
    while True:
        s = input(f"colors for {guess.upper()} (e.g. gybbb): ").strip().lower()
        if len(s) == length and set(s) <= set("gyb"):
            return [{"b": ABSENT, "y": PRESENT, "g": CORRECT}[c] for c in s]
        print(f"  need {length} letters, only g/y/b")


def score(guess, answer):
    """Feedback for one guess against a known answer (used for --answer/--bench)."""
    code = int(patterns(guess, to_array([answer]))[0])
    digits = []
    for _ in range(len(guess)):
        digits.append(code % 3)
        code //= 3
    return digits[::-1]


# ---------- opener cache ----------
# The first guess is the slow one (whole dictionary vs whole dictionary) and
# it's always the same for a given word list, so it gets cached.

def cached_opener(length, n_words):
    data = load_json(OPENER_CACHE) or {}
    return data.get(f"{length}:{n_words}")


def save_opener(length, n_words, word):
    data = load_json(OPENER_CACHE) or {}
    data[f"{length}:{n_words}"] = word
    save_json(OPENER_CACHE, data)


# ---------- main ----------

def solve(words, size, max_attempts, first_guess, answer=None, quiet=False):
    """Plays one game. With `answer` it scores itself, otherwise it asks you."""
    log = (lambda *a: None) if quiet else print
    candidates = list(words)
    used = set()

    for attempt in range(1, max_attempts + 1):
        log(f"\nattempt {attempt}/{max_attempts}, {len(candidates)} possible")

        if attempt == 1 and first_guess:
            guess = first_guess.lower()
        elif attempt == 1 and cached_opener(size, len(words)):
            guess = cached_opener(size, len(words))
        else:
            if attempt == 1:
                log("[guess] working out the best opener (slow the first time)...")
            guess, h = best_guess(words, candidates, used, quiet)
            log(f"[guess] {h:.3f} bits")
            if attempt == 1:
                save_opener(size, len(words), guess)

        used.add(guess)
        if answer:
            result = score(guess, answer)
        else:
            print(f"guess: {guess.upper()}")
            result = ask_feedback(guess, size)

        code = to_code(result)
        log(f"{guess}  {show(code, size)}")

        if all(r == CORRECT for r in result):
            log(f"\nsolved: '{guess}' in {attempt} guesses")
            return attempt

        candidates = filter_words(candidates, guess, code)
        if not candidates:
            # answer isn't in the word list, or a color was typed wrong
            log("[warn] no words left, resetting the pool")
            candidates = list(words)

    log(f"\nnot solved in {max_attempts} guesses. still possible: {candidates[:10]}")
    return None


def bench(words, size, n, first_guess):
    random.seed(0)
    answers = random.sample(words, min(n, len(words)))
    results = [solve(words, size, 10, first_guess, answer=a, quiet=True) for a in answers]
    solved = [r for r in results if r]
    print(f"solved {len(solved)}/{len(answers)}, "
          f"average {sum(solved) / max(len(solved), 1):.2f} guesses")


def main():
    ap = argparse.ArgumentParser(description="Entropy-based Wordle solver")
    ap.add_argument("--size", type=int, default=5, help="word length (default 5)")
    ap.add_argument("--max-attempts", type=int, default=6, help="guess limit (default 6)")
    ap.add_argument("--first-guess", help="force an opening word")
    ap.add_argument("--answer", help="play this word by itself instead of asking you")
    ap.add_argument("--bench", type=int, metavar="N", help="test on N random words")
    args = ap.parse_args()

    words = load_words(args.size)
    if args.bench:
        bench(words, args.size, args.bench, args.first_guess)
    else:
        solve(words, args.size, args.max_attempts, args.first_guess,
              answer=args.answer.lower() if args.answer else None)


if __name__ == "__main__":
    main()
