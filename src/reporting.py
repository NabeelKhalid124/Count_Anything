from .config import CATEGORIES


def print_progress(frame_idx, total, fps, avg_fps, total_counts):
    pct = int(frame_idx / total * 40) if total else 0
    bar = "#" * pct + "-" * (40 - pct)
    counts = "  ".join(f"{c}:{total_counts[c]}" for c in CATEGORIES)
    print(f"\r[{bar}] {frame_idx}/{total or '?'}  {fps:.1f} fps  {avg_fps:.1f} avg  |  {counts}   ",
          end="", flush=True)


def print_final_summary(counters, frame_idx):
    print("\n\n" + "=" * 54)
    print("FINAL SUMMARY (each object counted once)")
    print("=" * 54)
    grand = 0
    for cat in CATEGORIES:
        n = counters[cat].count
        grand += n
        print(f"  {cat.capitalize():<20}: {n:>5}")
    print("  " + "-" * 27)
    print(f"  {'TOTAL':<20}: {grand:>5}")
    print("=" * 54)
    print(f"  processed {frame_idx} frames")
