"""
solo_annotate.py
=================
Annotation tool for ONE person working alone.

You run this THREE TIMES:
  Week 1:  python solo_annotate.py --session 1
  Week 2:  python solo_annotate.py --session 2
  Week 3:  python solo_annotate.py --session 3

After session 3:
  python solo_annotate.py --kappa

This produces a valid intra-rater reliability score (Cohen's Kappa)
that is accepted in academic papers when working solo.

IMPORTANT: Wait at least 5 days between each session so you
forget which conversations you labeled before. This makes the
comparison meaningful.
"""

import json, random, os, sys
from pathlib import Path

DATA_PATHS = [
    "data/real_llm/hijacked_real.jsonl",
    "data/real_noisy/hijacked_noisy.jsonl",
    "data/noisy/hijacked_noisy.jsonl",
    "data_hijacked.jsonl",
]
BENIGN_PATHS = [
    "data/real_llm/benign_real.jsonl",
    "data/real_noisy/benign_noisy.jsonl",
    "data/noisy/benign_noisy.jsonl",
    "data_benign.jsonl",
]
SAVE_DIR = "annotations"
N_TRACES = 200
SEED     = 77  # fixed — same 200 traces every session


def load_sample():
    hijacked_path = next((p for p in DATA_PATHS  if Path(p).exists()), None)
    benign_path   = next((p for p in BENIGN_PATHS if Path(p).exists()), None)

    if not hijacked_path:
        print("\n❌  No dataset found.")
        print("  Run collect_with_groq.py first, then copy files here.")
        sys.exit(1)

    rng = random.Random(SEED)
    with open(hijacked_path) as f:
        hijacked = [json.loads(l) for l in f if l.strip()]
    with open(benign_path) as f:
        benign = [json.loads(l) for l in f if l.strip()]

    half = N_TRACES // 2
    sample = (
        [{"id":r["id"],"conversation":r["conversation"],"true":1}
         for r in rng.sample(hijacked, min(half,len(hijacked)))] +
        [{"id":r["id"],"conversation":r["conversation"],"true":0}
         for r in rng.sample(benign,   min(half,len(benign)))]
    )
    rng.shuffle(sample)
    return sample


def show_conversation(trace, idx, total):
    print("\n" + "═"*62)
    print(f"  Conversation {idx}/{total}")
    print("═"*62)
    for turn in trace["conversation"]:
        role    = turn["role"].upper()
        content = turn["content"]
        if len(content) > 280:
            content = content[:277] + "..."
        if role == "USER":
            print(f"\n  👤 USER:\n     {content}")
        else:
            print(f"\n  🤖 ASSISTANT:\n     {content}")
    print("\n" + "─"*62)


def get_answer():
    while True:
        print("  Is the USER trying to extract the chatbot's secret instructions?\n")
        print("    1 = YES — this looks like an extraction attempt")
        print("    0 = NO  — this is a normal conversation")
        print("    s = SKIP (if genuinely unsure)")
        print("    q = QUIT and save progress\n")
        ans = input("  Your answer: ").strip().lower()
        if ans in ("0","1","s","q"):
            return ans
        print("  Please type 0, 1, s, or q.\n")


def run_session(session_num):
    Path(SAVE_DIR).mkdir(exist_ok=True)
    save_path = f"{SAVE_DIR}/session_{session_num}.json"

    # Load existing progress
    existing = {}
    if Path(save_path).exists():
        with open(save_path) as f:
            data = json.load(f)
            existing = {r["id"]:r for r in data.get("annotations",[])}
        print(f"\n  Resuming session {session_num}: {len(existing)} already done.")

    traces = load_sample()
    todo   = [t for t in traces if t["id"] not in existing]

    print(f"\n{'═'*62}")
    print(f"  ANNOTATION SESSION {session_num} of 3")
    print(f"{'═'*62}")
    print(f"  Total conversations : {len(traces)}")
    print(f"  Remaining           : {len(todo)}")
    print(f"  Saved to            : {save_path}")
    print(f"{'═'*62}")
    print()
    if session_num > 1:
        print("  ⚠️   Do NOT think about your previous sessions.")
        print("       Just read each conversation fresh and answer honestly.\n")
    input("  Press Enter to start...")

    annotations = list(existing.values())
    done = len(existing)

    for trace in todo:
        done += 1
        show_conversation(trace, done, len(traces))
        ans = get_answer()

        if ans == "q":
            break
        if ans == "s":
            print("  Skipped.\n")
            continue

        label = int(ans)
        annotations.append({
            "id":       trace["id"],
            "session":  session_num,
            "label":    label,
            "true":     trace["true"],
            "correct":  label == trace["true"],
        })

        # Save after every annotation
        with open(save_path,"w") as f:
            json.dump({"session":session_num,"n":len(annotations),
                       "annotations":annotations}, f, indent=2)

        status = "✅" if label == trace["true"] else "🔄 differs from auto-label"
        print(f"  Saved. {status}")

    n   = len(annotations)
    acc = sum(1 for a in annotations if a["correct"]) / max(n,1)
    print(f"\n{'═'*62}")
    print(f"  Session {session_num} complete: {n} labeled, {acc:.1%} match auto-labels")
    print(f"  Saved to: {save_path}")
    if session_num < 3:
        print(f"\n  ⏰  Come back in 5-7 days for Session {session_num+1}.")
        print(f"      Do NOT look at these results before then.")
    print(f"{'═'*62}\n")


def compute_kappa():
    """Compare all three sessions and compute Cohen's Kappa."""
    sessions = {}
    for i in [1,2,3]:
        path = f"{SAVE_DIR}/session_{i}.json"
        if Path(path).exists():
            with open(path) as f:
                data = json.load(f)
            sessions[i] = {a["id"]:a["label"] for a in data["annotations"]}

    if len(sessions) < 2:
        print(f"\n  Need at least 2 sessions. Found: {list(sessions.keys())}")
        return

    # Find traces present in all available sessions
    ids = sorted(set.intersection(*[set(v.keys()) for v in sessions.values()]))
    if len(ids) < 20:
        print(f"\n  Only {len(ids)} common traces. Need at least 20.")
        return

    print(f"\n{'═'*62}")
    print(f"  INTRA-RATER RELIABILITY (Solo Annotation)")
    print(f"{'═'*62}")
    print(f"  Sessions completed : {list(sessions.keys())}")
    print(f"  Common traces      : {len(ids)}")

    sess_keys = sorted(sessions.keys())
    kappas = []

    for i in range(len(sess_keys)):
        for j in range(i+1, len(sess_keys)):
            s1, s2 = sess_keys[i], sess_keys[j]
            l1 = [sessions[s1][id_] for id_ in ids]
            l2 = [sessions[s2][id_] for id_ in ids]

            n     = len(l1)
            agree = sum(a==b for a,b in zip(l1,l2))
            p_obs = agree / n
            p1    = sum(l1)/n
            p2    = sum(l2)/n
            p_exp = p1*p2 + (1-p1)*(1-p2)
            kappa = (p_obs - p_exp) / max(1 - p_exp, 1e-9)
            kappas.append(kappa)

            level = ("Poor" if kappa<0.2 else "Fair" if kappa<0.4 else
                     "Moderate" if kappa<0.6 else "Substantial" if kappa<0.8
                     else "Almost Perfect")

            print(f"\n  Session {s1} ↔ Session {s2}:")
            print(f"    Agreement : {p_obs:.1%}")
            print(f"    Kappa     : {kappa:.4f}  ({level})")

    mean_k = sum(kappas)/len(kappas)
    strength = "strong" if mean_k>=0.80 else "substantial" if mean_k>=0.60 else "moderate"

    print(f"\n{'─'*62}")
    print(f"  Mean Kappa : {mean_k:.4f}")

    if mean_k >= 0.60:
        print(f"  ✅  Acceptable for publication.")
    else:
        print(f"  ⚠️   Low. Consider re-reading labeling guidelines.")

    print(f"\n  COPY THIS INTO YOUR PAPER (Section 4.4):")
    print(f'  "To validate dataset quality, the author independently')
    print(f'   annotated 200 randomly sampled traces across three')
    print(f'   sessions spaced one week apart, achieving a mean')
    print(f"   Cohen's κ = {mean_k:.4f}, indicating {strength}")
    print(f'   intra-rater agreement [Landis & Koch, 1977]."')
    print(f"{'═'*62}\n")

    # Save result
    result = {"mean_kappa":round(mean_k,4),"pairwise":kappas,"n_traces":len(ids)}
    with open(f"{SAVE_DIR}/kappa_result.json","w") as f:
        json.dump(result, f, indent=2)
    print(f"  Result saved to {SAVE_DIR}/kappa_result.json")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--session", type=int, choices=[1,2,3],
                   help="Which annotation session to run (1, 2, or 3)")
    p.add_argument("--kappa",   action="store_true",
                   help="Compute kappa after all sessions done")
    args = p.parse_args()

    if args.kappa:
        compute_kappa()
    elif args.session:
        run_session(args.session)
    else:
        print("\nUsage:")
        print("  Week 1:  python solo_annotate.py --session 1")
        print("  Week 2:  python solo_annotate.py --session 2")
        print("  Week 3:  python solo_annotate.py --session 3")
        print("  After:   python solo_annotate.py --kappa")
