# Wordle solver

Python bot that solves Wordle by picking the guess with the most expected information (Shannon entropy). You can use it as a helper for a real game, or let it play a word by itself.

## How it works

Every turn, for each word it could guess, it works out the color pattern (green/yellow/gray) that guess would get against every word still possible. Turning those pattern counts into probabilities gives the entropy:

```
H(guess) = -sum p(pattern) * log2(p(pattern))
```

High entropy means the guess splits the remaining words into many small groups, so on average it rules out the most words. After each guess it keeps only the words that would have given the same colors, and repeats.

The pattern calculation is vectorized with NumPy, so one guess is checked against every remaining word at once instead of looping word by word.

### Repeated letters

It follows the normal Wordle rules: greens are taken first, then yellows left to right, and a letter only turns yellow while the answer still has an unused copy of it. So `SPEED` against `ABIDE` gives one yellow E, not two. `test_patterns.py` checks a few of these cases.

### Other details

- The first guess is the slowest (whole dictionary against whole dictionary) and is always the same, so it's cached in `.wordle_cache/`.
- Words already guessed are never picked again.
- If no words are left (the answer isn't in the list, or a color was typed wrong), it resets the pool and keeps going.

## Word list

NLTK's `words` corpus (5-letter words), with a public GitHub word list and a small built-in list as backups.

## Run

```bash
pip install -r requirements.txt

python main.py                  # helper for a real game
python main.py --answer stone   # plays "stone" by itself
python main.py --bench 50       # average guesses over 50 random words
python test_patterns.py
```

In helper mode it prints a guess, you enter it in your game, then type the colors back: `g` green, `y` yellow, `b` gray, e.g. `gybbb`.

| Option | Default | |
|---|---|---|
| `--size` | 5 | word length |
| `--max-attempts` | 6 | guess limit |
| `--first-guess` | none | force an opening word |
| `--answer` | none | play this word by itself |
| `--bench N` | none | test on N random words |
