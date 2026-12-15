"""Count the volumes each published subset would select in every visit.

Uses only audit_metadata_output.json (gradient-table summaries) and subsets.json.

Usage: python -I -B check_subsets.py
"""
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, name)) as fh:
        return json.load(fh)


def main():
    audit, spec = load("audit_metadata_output.json"), load("subsets.json")
    visits = collections.defaultdict(dict)
    for key, row in audit["raw"].items():
        sub, ses, acq, part = key.split("/")
        if part != "mag" or not acq.startswith("D"):
            continue
        for shell in row["shells"]:
            if shell["b"] > 100:
                nominal = min((1000, 2500, 5000, 7350, 7500, 10000, 12500), key=lambda n: abs(n - shell["b"]))
                visits[f"{sub}/{ses}"][(nominal, int(acq[1:]))] = shell["n_axes"]
    names = list(spec["published_dwi_count"])
    print("visit          " + " ".join(f"{n:>13}" for n in names))
    for visit, shells in sorted(visits.items()):
        cells = []
        for name in names:
            wanted = [tuple(x) for x in spec[name]]
            absent = [w for w in wanted if w not in shells]
            total = sum(shells.get(w, 0) for w in wanted)
            flag = "" if not absent and total == spec["published_dwi_count"][name] else "*"
            cells.append(f"{total}{flag}".rjust(13))
        print(f"{visit:<15}" + " ".join(cells))
    print("* = a shell is absent or the count differs from the published count")


if __name__ == "__main__":
    main()
