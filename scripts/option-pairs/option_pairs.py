#!/usr/bin/env python3
"""Writes the rows of an option-pairs table: every two values of two dimensions stand in one row,
but for those a `never` line of the table names and those that leave a third dimension no value.
A `never` line of three values or four keeps them all out of one row, and each two of them stand in
some.

    python3 scripts/option-pairs/option_pairs.py TABLE...

A table's head is written by hand (its own comment says how); this replaces what follows its line
`rows`. A row that stands and that the head still allows is kept, at its number, since a recording
of Metal's answers goes with it; a row the head no longer allows gives its number to a new one, and
what pairs are then left go into rows at the end. New rows come from a fixed seed. The conformance
crate's own test holds that each pair is there (`cases::option_pairs`), whoever wrote the rows.
"""
import itertools
import random
import sys


def head(text):
    lines = text.split("\n")
    lines = [line for line in lines if line]
    at = lines.index("rows") if "rows" in lines else len(lines)
    kept, stood = lines[:at], [line.split("\t") for line in lines[at + 1 :]]
    dimensions, never, groups = [], set(), []
    for line in kept:
        kind, *fields = line.split("\t")
        if kind == "dimension":
            dimensions.append((fields[0], fields[1:]))
        elif kind == "never":
            values = frozenset(tuple(value.split("=")) for value in fields[:-1])
            if len(values) == 2:
                never.add(values)
            else:
                groups.append(values)
    return kept, stood, dimensions, never, groups


def rows(stood, dimensions, never, groups):
    chance = random.Random(1)
    names = [name for name, _ in dimensions]
    values = dict(dimensions)
    known = {(name, value) for name in names for value in values[name]}
    for named in [*never, *groups]:
        assert len(named) in (2, 3, 4) and named <= known, f"no such values: {sorted(named)}"
    apart = {value: set() for value in known}
    for one, two in map(tuple, never):
        apart[one].add(two)
        apart[two].add(one)
    pairs = [
        pair
        for a, b in itertools.combinations(names, 2)
        for pair in itertools.product([(a, v) for v in values[a]], [(b, v) for v in values[b]])
    ]
    more = True
    while more:
        more = False
        for one, two in pairs:
            gone = apart[one] | apart[two]
            if two not in apart[one] and any(
                all((name, value) in gone for value in values[name]) for name in names
            ):
                apart[one].add(two)
                apart[two].add(one)
                more = True
    owed = {frozenset(pair) for pair in pairs if pair[1] not in apart[pair[0]]}

    def finished(row, order):
        """`row` with a value for each dimension of `order`, the one that joins most owed pairs."""
        for at, name in enumerate(order):
            best = []
            for value in values[name]:
                new = (name, value)
                if any(new in apart[held] for held in row):
                    continue
                if any(group <= {new, *row} for group in groups):
                    continue
                gain = sum(frozenset((new, held)) in owed for held in row)
                best.append((gain, chance.random(), new))
            if not best:
                return None
            row = row + [max(best)[2]]
        return row

    def allowed(row):
        return (
            len(row) == len(names)
            and known.issuperset(row)
            and not any(two in apart[one] for one, two in itertools.combinations(row, 2))
            and not any(group <= set(row) for group in groups)
        )

    wanted, made = len(owed), []
    for row in stood:
        row = list(zip(names, row, strict=True))
        made.append(row if allowed(row) else None)
        if made[-1]:
            owed -= {frozenset(pair) for pair in itertools.combinations(row, 2)}
    free = [at for at, row in enumerate(made) if row is None]
    while owed:
        best, most = None, -1
        first = sorted(map(sorted, owed))
        for _ in range(60):
            start = [tuple(value) for value in chance.choice(first)]
            order = [name for name in names if name not in {held[0] for held in start}]
            chance.shuffle(order)
            row = finished(start, order)
            if row is None:
                continue
            gain = sum(frozenset(pair) in owed for pair in itertools.combinations(row, 2))
            if gain > most:
                best, most = row, gain
        assert best, f"no row takes any of {first[:4]}"
        owed -= {frozenset(pair) for pair in itertools.combinations(best, 2)}
        if free:
            made[free.pop(0)] = best
        else:
            made.append(best)
    made = [dict(row) for row in made if row]
    return [[row[name] for name in names] for row in made], (len(pairs), wanted)


def main():
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as table:
            kept, stood, dimensions, never, groups = head(table.read())
        made, taken = rows(stood, dimensions, never, groups)
        lines = kept + ["rows"] + ["\t".join(row) for row in made]
        with open(path, "w", encoding="utf-8") as table:
            table.write("\n".join(lines) + "\n")
        print(f"{path}: {len(dimensions)} dimensions, {taken[0]} pairs, {taken[1]} in {len(made)} rows")


main()
