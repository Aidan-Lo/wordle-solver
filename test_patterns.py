# quick checks for the pattern code: python test_patterns.py
from main import patterns, to_array, to_code, CORRECT as G, PRESENT as Y, ABSENT as B


def check(guess, answer, expected):
    got = patterns(guess, to_array([answer]))[0]
    assert got == to_code(expected), f"{guess} vs {answer}"


check("crane", "crane", [G, G, G, G, G])
check("crane", "fluid", [B, B, B, B, B])
check("speed", "abide", [B, B, Y, B, Y])   # only one e is yellow
check("geese", "eerie", [B, G, Y, B, G])   # green e's used first
check("aabbc", "ccbba", [Y, B, G, G, Y])   # one a in the answer -> one yellow

print("ok")
