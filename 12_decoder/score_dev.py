"""Score the decoder on the v2 dev set: how well does it read the v2 model's emojis back?

    python 12_decoder/score_dev.py          # count missing judgements, no API calls
    python 12_decoder/score_dev.py --run    # judge what is missing (API), then report

Reads runs/run_qwen2b_decoder/dev_decodes_qwen2b_decoder.csv (from train_decoder.ipynb): the v2 main
model's emojis for the 300 dev sentences, read back by the trained decoder and by the untrained Qwen.
The v2.1 judge compares each reading with the original sentence. Haiku's reading of the same emojis
was already judged in step 10 (10/results/dev_scores_main.csv), so it costs nothing here.
Only the 295 valid emoji outputs count: an invalid output isn't the decoder's fault.
"""

import argparse
import csv
import random
from pathlib import Path

import anthropic

from emoji_eval.roundtrip import JUDGE_PROMPT_V21, JUDGE_V21_CACHE_FILE, judge_v2, load_judge_v2_cache

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUN = "qwen2b_decoder"
DECODES = HERE / "runs" / f"run_{RUN}" / f"dev_decodes_{RUN}.csv"
HAIKU = REPO / "10_v2_fine_tuning" / "results" / "dev_scores_main.csv"
READERS = {"trained": "decoded", "untrained": "decoded_untrained"}

# Rough cost per judgement in dollars (Sonnet 5.5 $2/$10 per MTok; ~4 characters per token), as in step 10.
JUDGE_COST = (len(JUDGE_PROMPT_V21) / 4 + 80) * 2e-6 + 250 * 10e-6


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bootstrap(values: list[float], n: int = 2000) -> str:
    rng = random.Random(7)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return f"{sum(values) / len(values):+.2f} [{means[int(0.025 * n)]:+.2f}, {means[int(0.975 * n) - 1]:+.2f}]"


def mean_ci(values: list[float]) -> str:
    return bootstrap(values).replace("+", "")


def load() -> tuple[list[dict], dict[str, dict]]:
    """Decoder rows and Haiku rows by id, valid emoji outputs only, same order and emojis."""
    if not DECODES.exists():
        raise SystemExit(f"No decodes yet: unzip the Colab archive into {DECODES.parent.relative_to(REPO)}/")
    haiku = {r["id"]: r for r in read_csv(HAIKU)}
    rows = read_csv(DECODES)
    if [r["id"] for r in rows] != list(haiku):
        raise SystemExit("Decodes don't match the step 10 dev ids and order")
    for r in rows:
        if r["output"] != haiku[r["id"]]["output"]:
            raise SystemExit(f"{r['id']}: emojis differ from step 10, wrong dev_outputs file uploaded?")
    valid = [r for r in rows if haiku[r["id"]]["valid_v2"] == "ok"]
    print(f"{len(valid)}/{len(rows)} valid emoji outputs scored")
    return valid, haiku


def count_missing(rows: list[dict]) -> None:
    judgements = load_judge_v2_cache(JUDGE_V21_CACHE_FILE)
    missing = {(r["sentence"], r[col]) for r in rows for col in READERS.values()
               if r[col].strip() and (r["sentence"], r[col]) not in judgements}
    print(f"Missing: {len(missing)} Sonnet judgements, roughly ${len(missing) * JUDGE_COST:.2f}. "
          "Run with --run to make these calls.")


def score(rows: list[dict], haiku: dict[str, dict]) -> list[dict]:
    judgements = load_judge_v2_cache(JUDGE_V21_CACHE_FILE)
    client = anthropic.Anthropic(max_retries=5)
    out = []
    for i, r in enumerate(rows, 1):
        h = haiku[r["id"]]
        row = {k: r[k] for k in ("id", "lang", "source", "type", "sentence", "output")}
        row.update(haiku=h["guess"], haiku_score=float(h["score"]))
        for name, col in READERS.items():
            result = judge_v2(client, judgements, r["sentence"], r[col], version="v2.1")
            row.update({name: r[col], f"{name}_score": result["score"],
                        **{f"{name}_{c}": result[c] for c in ("topic", "event", "outcome")}})
        out.append(row)
        if i % 50 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
    path = HERE / "results" / "dev_scores_decoder.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"Wrote {path.relative_to(REPO)}")
    return out


def report(rows: list[dict]) -> None:
    def cells() -> list[tuple[str, list[dict]]]:
        out = [("all", rows)]
        out += [(lang, [r for r in rows if r["lang"] == lang]) for lang in ("en", "fr", "es")]
        out += [(src, [r for r in rows if r["source"] == src]) for src in ("real", "ai")]
        return out

    readers = ("trained", "untrained", "haiku")
    print("\nReading the v2 model's emojis back, v2.1 judge (0-1), with 95% intervals")
    for label, subset in cells():
        print(f"  {label:<5} {len(subset):>3}  " +
              "  ".join(f"{name} {mean_ci([r[f'{name}_score'] for r in subset])}" for name in readers))

    for a, b in (("trained", "untrained"), ("trained", "haiku")):
        print(f"\n{a} - {b}, paired on the same emojis")
        for label, subset in cells():
            print(f"  {label:<5} {bootstrap([r[f'{a}_score'] - r[f'{b}_score'] for r in subset])}")

    print("\nBy type")
    print(f"  {'':<14}" + "".join(f"{name:>10}" for name in readers))
    for t in sorted({r["type"] for r in rows}):
        subset = [r for r in rows if r["type"] == t]
        print(f"  {t:<14}" + "".join(f"{sum(r[f'{n}_score'] for r in subset) / len(subset):>10.2f}"
                                     for n in readers))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="make the API calls and report")
    args = parser.parse_args()
    rows, haiku = load()
    count_missing(rows)
    if args.run:
        report(score(rows, haiku))


if __name__ == "__main__":
    main()
