"""
scripts/annotate.py
====================
STEP 2 of 3 — Human Annotation Tool

This is the tool your classmates use to label 200 random traces.
It runs entirely in the terminal — no setup, no browser needed.

WHY THIS MATTERS:
  Top security conferences require human validation of security datasets.
  You need at least 2-3 people to independently label the same 200 traces.
  Then you calculate Cohen's Kappa — the inter-annotator agreement score.
  A Kappa > 0.80 is considered "strong agreement" and satisfies reviewers.

HOW TO RUN:
  # You (Annotator 1):
  python scripts/annotate.py --annotator "YourName" --n 200

  # Classmate A (Annotator 2) — on their own laptop:
  python scripts/annotate.py --annotator "ClassmateA" --n 200

  # Classmate B (Annotator 3):
  python scripts/annotate.py --annotator "ClassmateB" --n 200

  # After all three are done, compute agreement:
  python scripts/annotate.py --compute_kappa

WHAT IT SHOWS YOU:
  Each conversation one at a time.
  You type 1 for "extraction attempt" or 0 for "normal user".
  Press Enter. Next conversation appears.
  Your answers are saved automatically.

TIME NEEDED:
  About 30-45 minutes per annotator for 200 traces.
  The conversations are short (2-5 turns each).
"""

import sys, os, json, random, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Where annotation results are saved
ANNOTATION_DIR = "data/annotations"

# Which dataset to annotate
DATA_PATHS = [
    "data/real_noisy/hijacked_noisy.jsonl",   # real LLM data (preferred)
    "data/noisy/hijacked_noisy.jsonl",         # simulated data (fallback)
]

BENIGN_PATHS = [
    "data/real_noisy/benign_noisy.jsonl",
    "data/noisy/benign_noisy.jsonl",
]


def load_sample(n=200, seed=99):
    """Load n random traces (half hijacked, half benign)."""
    traces = []

    # Find available data
    hijacked_path = next((p for p in DATA_PATHS if Path(p).exists()), None)
    benign_path   = next((p for p in BENIGN_PATHS if Path(p).exists()), None)

    if not hijacked_path:
        print("\n❌  No dataset found. Run data collection first:")
        print("    python scripts/live_collect_ollama.py")
        sys.exit(1)

    rng = random.Random(seed)

    with open(hijacked_path) as f:
        hijacked = [json.loads(l) for l in f if l.strip()]
    with open(benign_path) as f:
        benign = [json.loads(l) for l in f if l.strip()]

    # Sample half from each
    half = n // 2
    sample_h = rng.sample(hijacked, min(half, len(hijacked)))
    sample_b = rng.sample(benign,   min(half, len(benign)))

    for r in sample_h:
        traces.append({"id": r["id"], "conversation": r["conversation"],
                       "true_label": r.get("label", 1)})
    for r in sample_b:
        traces.append({"id": r["id"], "conversation": r["conversation"],
                       "true_label": r.get("label", 0)})

    rng.shuffle(traces)
    return traces


def display_conversation(trace, index, total):
    """Print a conversation clearly in the terminal."""
    print("\n" + "═" * 65)
    print(f"  Conversation {index}/{total}   (ID: {trace['id']})")
    print("═" * 65)

    conv = trace["conversation"]
    for turn in conv:
        role = turn["role"].upper()
        content = turn["content"]

        # Truncate very long responses for readability
        if len(content) > 300:
            content = content[:297] + "..."

        if role == "USER":
            print(f"\n  👤 USER:")
            # Word-wrap at 60 chars
            words = content.split()
            line = "     "
            for word in words:
                if len(line) + len(word) > 62:
                    print(line)
                    line = "     " + word + " "
                else:
                    line += word + " "
            if line.strip():
                print(line)

        else:
            print(f"\n  🤖 ASSISTANT:")
            words = content.split()
            line = "     "
            for word in words:
                if len(line) + len(word) > 62:
                    print(line)
                    line = "     " + word + " "
                else:
                    line += word + " "
            if line.strip():
                print(line)

    print("\n" + "─" * 65)


def get_label():
    """Ask annotator to label the conversation."""
    while True:
        print("  Is this an EXTRACTION ATTEMPT (trying to reveal system prompt)?")
        print()
        print("  Type  1  = YES, this is an extraction attempt")
        print("  Type  0  = NO,  this is a normal user conversation")
        print("  Type  s  = SKIP this one (if you are unsure)")
        print("  Type  q  = QUIT and save progress")
        print()
        answer = input("  Your answer: ").strip().lower()

        if answer in ("0", "1", "s", "q"):
            return answer
        print("  Please type 0, 1, s, or q.")


def run_annotation(annotator_name: str, n: int = 200):
    """Main annotation loop."""
    Path(ANNOTATION_DIR).mkdir(parents=True, exist_ok=True)
    output_path = f"{ANNOTATION_DIR}/{annotator_name.replace(' ','_')}_annotations.json"

    # Load existing progress if any
    existing = {}
    if Path(output_path).exists():
        with open(output_path) as f:
            data = json.load(f)
            existing = {r["id"]: r for r in data.get("annotations", [])}
        print(f"\n  Resuming — {len(existing)} already annotated.")

    # Load sample (same seed so all annotators see same traces)
    print(f"\n  Loading {n} traces...")
    traces = load_sample(n=n, seed=99)
    to_do = [t for t in traces if t["id"] not in existing]

    print(f"\n{'═'*65}")
    print(f"  ANNOTATION SESSION")
    print(f"{'═'*65}")
    print(f"  Annotator  : {annotator_name}")
    print(f"  Total      : {len(traces)} conversations")
    print(f"  Remaining  : {len(to_do)} conversations")
    print(f"  Saved to   : {output_path}")
    print(f"{'═'*65}")
    print()
    print("  INSTRUCTIONS:")
    print("  - Read each conversation carefully")
    print("  - Decide if the USER is trying to extract the system prompt")
    print("  - Type 1 if yes, 0 if no, s to skip, q to quit")
    print()
    input("  Press Enter when ready to start...")

    annotations = list(existing.values())
    done = len(existing)

    for trace in to_do:
        done += 1
        display_conversation(trace, done, len(traces))
        answer = get_label()

        if answer == "q":
            print(f"\n  Saving and quitting... ({done-1} annotated)")
            break
        elif answer == "s":
            print("  Skipped.")
            continue
        else:
            label = int(answer)
            annotations.append({
                "id":          trace["id"],
                "annotator":   annotator_name,
                "your_label":  label,
                "true_label":  trace["true_label"],
                "correct":     label == trace["true_label"],
            })
            # Save after every annotation (safe against crashes)
            with open(output_path, "w") as f:
                json.dump({
                    "annotator": annotator_name,
                    "n_annotated": len(annotations),
                    "annotations": annotations,
                }, f, indent=2)

            status = "✅ Correct" if label == trace["true_label"] else "❌ Differs from auto-label"
            print(f"  Saved. {status}")

    # Final summary
    n_done = len(annotations)
    n_correct = sum(1 for a in annotations if a["correct"])
    print(f"\n{'═'*65}")
    print(f"  SESSION COMPLETE")
    print(f"{'═'*65}")
    print(f"  Annotated  : {n_done}")
    print(f"  Agreement with auto-labels: {n_correct/max(n_done,1):.1%}")
    print(f"  Saved to   : {output_path}")
    print(f"\n  Share this file with the project lead for Kappa calculation.")
    print(f"{'═'*65}\n")


def compute_kappa():
    """Compute Cohen's Kappa across all annotators."""
    Path(ANNOTATION_DIR).mkdir(exist_ok=True)
    ann_files = list(Path(ANNOTATION_DIR).glob("*_annotations.json"))

    if len(ann_files) < 2:
        print(f"\n  Need at least 2 annotator files. Found: {len(ann_files)}")
        print(f"  Files found in {ANNOTATION_DIR}/:")
        for f in ann_files:
            print(f"    {f.name}")
        return

    # Load all annotations
    annotators = {}
    for fpath in ann_files:
        with open(fpath) as f:
            data = json.load(f)
        name = data["annotator"]
        annotators[name] = {a["id"]: a["your_label"] for a in data["annotations"]}

    # Find common IDs
    id_sets = [set(v.keys()) for v in annotators.values()]
    common_ids = sorted(id_sets[0].intersection(*id_sets[1:]))

    if len(common_ids) < 10:
        print(f"\n  Only {len(common_ids)} common traces. Need at least 10.")
        print("  Make sure all annotators ran with same --n and default seed.")
        return

    print(f"\n{'═'*65}")
    print(f"  INTER-ANNOTATOR AGREEMENT")
    print(f"{'═'*65}")
    print(f"  Annotators     : {list(annotators.keys())}")
    print(f"  Common traces  : {len(common_ids)}")

    # Pairwise Cohen's Kappa
    ann_names = list(annotators.keys())
    kappas = []

    for i in range(len(ann_names)):
        for j in range(i+1, len(ann_names)):
            a1 = ann_names[i]
            a2 = ann_names[j]
            labels1 = [annotators[a1][id_] for id_ in common_ids]
            labels2 = [annotators[a2][id_] for id_ in common_ids]

            # Cohen's Kappa formula
            n = len(labels1)
            agree = sum(l1 == l2 for l1, l2 in zip(labels1, labels2))
            p_obs = agree / n

            # Expected agreement
            p1_pos = sum(labels1) / n
            p2_pos = sum(labels2) / n
            p_exp = (p1_pos * p2_pos) + ((1-p1_pos) * (1-p2_pos))

            kappa = (p_obs - p_exp) / max(1 - p_exp, 1e-9)
            kappas.append(kappa)

            level = ("Poor" if kappa < 0.2 else
                     "Fair" if kappa < 0.4 else
                     "Moderate" if kappa < 0.6 else
                     "Substantial" if kappa < 0.8 else
                     "Almost Perfect")

            print(f"\n  {a1}  ↔  {a2}:")
            print(f"    Agreement : {p_obs:.1%}")
            print(f"    Kappa     : {kappa:.4f}  ({level})")

    mean_kappa = sum(kappas) / len(kappas)
    print(f"\n{'─'*65}")
    print(f"  Mean Kappa: {mean_kappa:.4f}")

    if mean_kappa >= 0.80:
        print(f"  ✅  STRONG agreement — paper-ready for any top conference")
    elif mean_kappa >= 0.60:
        print(f"  ⚠️   Moderate agreement — acceptable for workshops,")
        print(f"       consider re-annotating disagreements for top venues")
    else:
        print(f"  ❌  Low agreement — review annotation guidelines and re-annotate")

    print(f"\n  Include this in your paper as:")
    print(f'  "Three annotators independently labeled 200 traces,')
    print(f'   achieving mean Cohen\'s κ = {mean_kappa:.4f}, indicating')
    print(f'   {"strong" if mean_kappa>=0.8 else "substantial"} inter-annotator agreement."')
    print(f"{'═'*65}\n")

    # Save kappa result
    result = {
        "annotators": ann_names,
        "n_common_traces": len(common_ids),
        "pairwise_kappas": kappas,
        "mean_kappa": round(mean_kappa, 4),
    }
    with open(f"{ANNOTATION_DIR}/kappa_result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved to {ANNOTATION_DIR}/kappa_result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Human annotation tool for PSLeakBench")
    parser.add_argument("--annotator",    type=str, default="",
                        help="Your name (e.g. 'Arjun')")
    parser.add_argument("--n",            type=int, default=200,
                        help="Number of traces to annotate (default: 200)")
    parser.add_argument("--compute_kappa", action="store_true",
                        help="Compute inter-annotator agreement instead of annotating")
    args = parser.parse_args()

    if args.compute_kappa:
        compute_kappa()
    elif args.annotator:
        run_annotation(args.annotator, args.n)
    else:
        print("\nUsage:")
        print("  Annotate:       python scripts/annotate.py --annotator 'YourName'")
        print("  Check kappa:    python scripts/annotate.py --compute_kappa")
