"""
    python src/score.py                     score the Llama 3.1 + RAG rows of v3 first
    python src/score.py --all               then every other unscored row
    python src/score.py --tag v2            score a different evaluation run

For each answer it shows: the engine, its key sensors, the FULL text of every retrieved
passage, and the answer. You type the scores; it saves after every row, so you can stop
(type q) and carry on later - rows you have already scored are skipped.

The judging is yours. This script only displays things and does the bookkeeping.
"""
import csv
import json
import re
import sys
import textwrap
from pathlib import Path

args = sys.argv[1:]
tag = args[args.index("--tag") + 1] if "--tag" in args else "v3"
csv_path = Path(f"results/eval_results_{tag}.csv")
json_path = Path(f"results/eval_full_{tag}.json")

RUBRIC = """
SCORING RUBRIC (keep it the same for every row)
  Relevant passages 0-4 : how many of the passages help explain THIS engine's problem
                          or what to do about it
  Citations             : y = every cited passage says what the answer claims
                          p = some do (partly)      n = none do
  Each action 0-2       : 2 = specific action that fits the symptoms
                          1 = vague (monitor, analyse data, consult manual)
                          0 = wrong / not supported by the sensor data
                          (HEALTHY engine, predicted RUL 100+: "routine monitoring"
                           IS the right action -> 2; an urgent repair -> 0)
"""

rows = list(csv.DictReader(open(csv_path)))
fields = list(rows[0].keys())
full = {(str(r["engine"]), r["model"], r["condition"]): r for r in json.load(open(json_path))}


def save():
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def wrap(text, indent="    "):
    return textwrap.fill(" ".join(text.split()), width=100,
                         initial_indent=indent, subsequent_indent=indent)


def ask(question, valid):
    """Keep asking until the answer is one of `valid` (or q / s)."""
    while True:
        try:
            a = input(f"{question} ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "q"
        if a in ("q", "s") or a in valid:
            return a
        print(f"    Please type one of: {', '.join(valid)}   (s = skip row, q = quit)")


def actions_of(answer):
    m = re.search(r"ACTIONS:(.*)", answer, re.IGNORECASE | re.DOTALL)
    part = m.group(1) if m else ""
    return [a.strip() for a in re.findall(r"^\s*\d+[.)]\s*(.+)$", part, re.MULTILINE)]


def scored(r):
    return r["MANUAL_action_quality_0to2"].strip() != ""


# Llama 3.1 + RAG first (the chosen configuration), then the rest if --all
order = [r for r in rows if r["model"] == "llama3.1" and r["condition"] == "rag"]
if "--all" in args:
    order += [r for r in rows if r not in order]

todo = [r for r in order if not scored(r)]
print(RUBRIC)
print(f"{len(todo)} row(s) to score in {csv_path}.  Type q at any prompt to save and stop.\n")

for n, r in enumerate(todo, start=1):
    f = full[(r["engine"], r["model"], r["condition"])]
    rag = r["condition"] == "rag"
    print("=" * 100)
    print(f"[{n}/{len(todo)}]  Engine {r['engine']} | {r['model']} | {r['condition'].upper()} | "
          f"predicted RUL {r['pred_rul']} | true RUL {r['true_rul']}")
    print("Key sensors: " + "; ".join(f"{s} ({d}) {dirn} {c:+.2f}"
                                       for s, d, dirn, c in f["top_sensors"]))
    if rag:
        print("\nRETRIEVED PASSAGES (read these to judge relevance and citations):")
        for i, (p, _, _) in enumerate(f["hits"], start=1):
            print(f"\n  [{i}] {p['source']}, page {p['page']}")
            print(wrap(p["text"]))
    print("\nANSWER:")
    print(textwrap.indent(r["final_answer"].strip(), "    "))
    print()

    if rag:
        a = ask("Relevant passages (0-4)?", ["0", "1", "2", "3", "4"])
        if a in ("q", "s"):
            if a == "q":
                break
            continue
        rel = a
        a = ask("Citations supported (y / p / n)?", ["y", "p", "n"])
        if a in ("q", "s"):
            if a == "q":
                break
            continue
        cite = {"y": "yes", "p": "partly", "n": "no"}[a]
    else:
        rel, cite = "n/a", "n/a"

    acts = actions_of(r["final_answer"])
    scores, stop = [], None
    if acts:
        for i, act in enumerate(acts, start=1):
            a = ask(f"Action {i} \"{act[:70]}{'...' if len(act) > 70 else ''}\"  score (0/1/2)?",
                    ["0", "1", "2"])
            if a in ("q", "s"):
                stop = a
                break
            scores.append(int(a))
    else:
        a = ask("No numbered actions (e.g. 'None beyond routine monitoring'). "
                "Is that right for this engine? score (0/1/2)?", ["0", "1", "2"])
        if a in ("q", "s"):
            stop = a
        else:
            scores.append(int(a))
    if stop == "q":
        break
    if stop == "s":
        continue

    note = input("Notes (optional, press Enter to skip)? ").strip()
    r["MANUAL_relevant_passages_0to4"] = rel
    r["MANUAL_citations_supported_yes_no_partly"] = cite
    r["MANUAL_action_quality_0to2"] = f"{sum(scores) / len(scores):.2f}"
    r["MANUAL_notes"] = (f"actions {scores}" + (f"; {note}" if note else ""))
    save()
    print(f"Saved: relevance {rel}, citations {cite}, action quality "
          f"{r['MANUAL_action_quality_0to2']} (actions {scores})\n")

save()
done = sum(scored(r) for r in rows)
print(f"\nStopped. {done} of {len(rows)} rows scored in {csv_path}. Run again to continue.")
