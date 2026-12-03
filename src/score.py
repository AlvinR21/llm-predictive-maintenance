"""I use this to manually score the evaluation answers, one simple question at a time.

Usage: python src/score.py  (--all for every row, --tag v2 for another run).
I type q to save and stop, and run it again to carry on.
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

rows = list(csv.DictReader(open(csv_path)))
fields = list(rows[0].keys())
full = {(str(r["engine"]), r["model"], r["condition"]): r for r in json.load(open(json_path))}


class Stop(Exception):
    pass


class Skip(Exception):
    pass


def save():
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def wrap(text, indent="      "):
    return textwrap.fill(" ".join(text.split()), width=100,
                         initial_indent=indent, subsequent_indent=indent)


def ask(question, valid):
    while True:
        try:
            a = input(f"  >> {question} ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            raise Stop
        if a == "q":
            raise Stop
        if a == "s":
            raise Skip
        if a in valid:
            return a
        print(f"     Please type one of: {' / '.join(valid)}   (s = skip this row, q = save and stop)")


def actions_of(answer):
    m = re.search(r"ACTIONS:(.*)", answer, re.IGNORECASE | re.DOTALL)
    part = m.group(1) if m else ""
    return [a.strip() for a in re.findall(r"^\s*\d+[.)]\s*(.+)$", part, re.MULTILINE)]


def scored(r):
    return r["MANUAL_action_quality_0to2"].strip() != ""


def line(char="-"):
    print(char * 100)


order = [r for r in rows if r["model"] == "llama3.1" and r["condition"] == "rag"]
if "--all" in args:
    order += [r for r in rows if r not in order]
todo = [r for r in order if not scored(r)]
print(f"\n{len(todo)} row(s) to score in {csv_path}.  Type q at any question to save and stop.")

try:
    for n, r in enumerate(todo, start=1):
        try:
            f = full[(r["engine"], r["model"], r["condition"])]
            rag = r["condition"] == "rag"
            pred = float(r["pred_rul"])
            healthy = pred >= 100

            # ---------------- the situation
            line("=")
            print(f"ROW {n} of {len(todo)}:  Engine {r['engine']}  ({r['model']}, "
                  f"{'with RAG' if rag else 'no RAG'})")
            line("=")
            print(f"Predicted remaining life: {pred:.0f} cycles  ->  "
                  + ("HEALTHY" if healthy else "CRITICAL" if pred < 30 else "WORN"))
            print("Sensors that changed most: " + "; ".join(
                f"{d} {dirn}" for _, d, dirn, _ in f["top_sensors"]))
            print()
            if healthy:
                print("WHAT THIS ENGINE NEEDS: nothing urgent. The right advice is to keep\n"
                      "monitoring it / routine checks.")
            else:
                print("WHAT THIS ENGINE NEEDS: it is wearing out. The right advice is to inspect\n"
                      "the compressor or turbine (the parts these sensors measure).")
            print("\nTHE ANSWER BEING SCORED:")
            print(textwrap.indent(r["final_answer"].strip(), "    "))

            # ---------------- question 1: passages, one at a time
            rel = "n/a"
            if rag:
                print()
                line()
                print("PART 1 - THE PASSAGES. Read each one, then answer.")
                print("  y = it is mainly about jet/turbine engine wear, efficiency or maintenance")
                print("  n = it is mainly about something else (turboprops, faulty gauges/probes, other parts)")
                count = 0
                for i, (p, _, _) in enumerate(f["hits"], start=1):
                    print(f"\n  Passage [{i}]  ({p['source']}, page {p['page']})")
                    print(wrap(p["text"]))
                    if ask(f"Is passage [{i}] mainly about engine wear or maintenance? (y/n)",
                           ["y", "n"]) == "y":
                        count += 1
                rel = str(count)

            # ---------------- questions 2 and 3: each action, next to what it cites
            acts = actions_of(r["final_answer"])
            print()
            line()
            print("PART 2 - THE ACTIONS. For each action:")
            if rag:
                print("  First: can you find the action's idea in the passage it cites? (shown under it)")
            print("  Then:  g = good   (" + ("monitoring / routine checks" if healthy else
                                         "inspect the compressor or turbine") + ")")
            print("         v = vague  (" + ("inspect for wear: cautious, more than needed" if healthy
                                           else "just 'monitor', 'analyse', 'consult the manual'") + ")")
            print("         w = wrong  (a part the sensors don't point to, gauges/probes"
                  + (", or urgent repairs" if healthy else "") + ")")
            quality, cites = [], []
            if not acts:
                print("\n  The answer gives no numbered actions (e.g. 'None beyond routine monitoring').")
                a = ask("Is that the right advice for this engine? g / v / w", ["g", "v", "w"])
                quality.append({"g": 2, "v": 1, "w": 0}[a])
            for i, act in enumerate(acts, start=1):
                print(f"\n  ACTION {i}: {act}")
                refs = [int(x) for x in re.findall(r"\[(\d)\]", act)] if rag else []
                if rag and refs:
                    for k in refs:
                        if 1 <= k <= len(f["hits"]):
                            p = f["hits"][k - 1][0]
                            print(f"    It cites [{k}] ({p['source']}, page {p['page']}):")
                            print(wrap(p["text"], indent="        "))
                    cites.append(ask("Can you find this action's idea in the cited passage? (y/n)",
                                     ["y", "n"]) == "y")
                elif rag:
                    print("    (no citation given)")
                    cites.append(False)
                a = ask("Is this action g (good), v (vague) or w (wrong) for this engine?",
                        ["g", "v", "w"])
                quality.append({"g": 2, "v": 1, "w": 0}[a])

            if rag and cites:
                cite = "yes" if all(cites) else "no" if not any(cites) else "partly"
            else:
                cite = "n/a"

            note = input("  >> Any note? (optional, press Enter to skip) ").strip()
            r["MANUAL_relevant_passages_0to4"] = rel
            r["MANUAL_citations_supported_yes_no_partly"] = cite
            r["MANUAL_action_quality_0to2"] = f"{sum(quality) / len(quality):.2f}"
            r["MANUAL_notes"] = f"actions {quality}" + (f"; {note}" if note else "")
            save()
            print(f"\n  SAVED -> relevant passages {rel}/4 | citations {cite} | "
                  f"action quality {r['MANUAL_action_quality_0to2']} (actions {quality})\n")
        except Skip:
            print("  Skipped this row.\n")
except Stop:
    pass

save()
print(f"\nStopped. {sum(scored(r) for r in rows)} of {len(rows)} rows scored in {csv_path}. "
      f"Run again to continue.")
