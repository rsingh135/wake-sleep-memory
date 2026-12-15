"""What a model bills for the image tail of an optical condition, per token of the text drawn:
the number a condition's ``QuoteImages.cost`` has to cover on that model.

    uv run --extra optical --extra embed python scripts/optical_calibrate.py \\
        --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --px 14 --max-images 6 --cost 0.68

For the first dev questions it builds the prompt the condition would send (notes come from
the response cache, so the model's notes must already be written), sends it once with its
images and once with its text alone, one output token each, and reports the difference. It
also shows whether the model takes ``--max-images`` images at all. Pick ``--cost`` so that
"mean billed" comes out at or under what the text harness bills on the same questions.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
from harness.llm import default_llm
from longmemeval.conditions import QuoteImages, _memory
from longmemeval.loader import DATA_DIR, load, path_of, split
from longmemeval.run import SYSTEM, build_optical_prompt
from memory.base import approx_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--px", type=int, required=True)
    parser.add_argument("--cost", type=float, required=True, help="the cost to try")
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--questions", type=int, default=12)
    parser.add_argument("--note-effort", default="minimal")
    parser.add_argument("--budget", type=int, default=2000)
    args = parser.parse_args()

    llm = default_llm()
    how = QuoteImages(
        cost=args.cost,
        px=args.px,
        text_share=0.4,
        by_day=True,
        careful=True,
        max_images=args.max_images,
    )
    make = _memory("lru", archive=True, dense=True, record=True, optical=how, suffix="calibrate")
    condition = make(llm, args.model, args.budget, args.note_effort)
    instances = split(load(path_of("s", DATA_DIR)), "dev")[: args.questions]

    def one(instance):
        history, _ = condition.recall(instance, args.budget)
        before, images, captions, after = build_optical_prompt(
            instance, history, condition.heading, how
        )
        if not images:
            return None
        ask = dict(model=args.model, system=SYSTEM, max_tokens=1, effort="minimal", tag="calib")
        with_images = llm.complete(
            prompt=before, images=images, captions=captions, after_images=after, **ask
        )
        text_only = llm.complete(prompt="\n".join([before, *captions, after]), **ask)
        return {
            "images": len(images),
            "billed": with_images.usage.input_tokens,
            "for_images": with_images.usage.input_tokens - text_only.usage.input_tokens,
            "captions": sum(approx_tokens(c) + 1 for c in captions),
            "drawn": approx_tokens(history) - approx_tokens(before),
        }

    with ThreadPoolExecutor(6) as pool:
        rows = [row for row in pool.map(one, instances) if row]
    billed = sum(row["for_images"] + row["captions"] for row in rows)
    inputs = [row["billed"] for row in rows]
    print(f"{len(rows)} questions with images, at most {max(r['images'] for r in rows)} each")
    print(f"billed per token of text drawn: {billed / sum(r['drawn'] for r in rows):.3f}")
    print(f"mean billed input: {sum(inputs) / len(inputs):.0f}, max {max(inputs)}")


if __name__ == "__main__":
    main()
