# Present a saved prediction pair, method results and examples from each selector.
"""Replay one saved GSM8K prediction pair and examples from three selectors."""

import argparse
import json
from pathlib import Path
from textwrap import fill, wrap


RESULTS = (
    ("Untouched Base", "6.52%", "-"),
    ("Random", "56.84%", "31.9 min"),
    ("MiniLM Coverage", "56.96%", "38.5 min"),
    ("Adapted RDS+", "55.70%", "57.4 min"),
)

SELECTION_RULES = (
    "Seeded shuffle",
    "Nearest to centroid per turn",
    "Best unused match per query",
)


# Show the generated text alongside the number the evaluation parser actually scored.
def show_predictions(sample):
    print(f"1. Saved GSM8K test example (row index {sample['test_index']})")
    print(fill(sample["question"], width=90))
    print(f"Reference answer: {sample['reference']}")
    for label, output in zip(("Untouched Base", "Fine-tuned LoRA"), sample["outputs"]):
        tokens = output["output_tokens"]
        stop = ", generation cap reached" if output["generation_cap"] else ""
        print(f"\n{label} ({output['run']}, {tokens} tokens{stop})")
        for line in output["generated"].splitlines():
            print(fill(line, width=88, initial_indent="  ", subsequent_indent="  "))
        prediction = output["prediction"] if output["prediction"] is not None else "none"
        match = "yes" if output["correct"] else "no"
        print(f"  Scored answer: {prediction} | Exact numeric match: {match}")


# Print the reported method accuracies and runtimes side by side.
def show_results():
    print("2. Verified results on 1,319 GSM8K test questions")
    print(f"{'Method':<20} {'Test accuracy':>13} {'Select + train':>15}")
    print("-" * 50)
    for method, accuracy, runtime in RESULTS:
        print(f"{method:<20} {accuracy:>13} {runtime:>15}")
    print("Fine-tuned rows report means across three seeds.")


# Display examples from each selector in parallel columns for comparison.
def show_selections(selections):
    print("3. Saved training examples selected from MetaMathQA")
    print("First two picks in each run's selection order. Snippets may be shortened.")

    def print_row(cells):
        width = 30
        columns = [wrap(cell, width=width) for cell in cells]
        for index in range(max(map(len, columns))):
            print(" | ".join(
                f"{column[index] if index < len(column) else '':<{width}}"
                for column in columns
            ).rstrip())

    print()
    print_row([f"{item['method']} ({item['run']})" for item in selections])
    print_row(SELECTION_RULES)
    for group in zip(*(item["examples"] for item in selections)):
        print()
        print_row([example["detail"] for example in group])
        print_row([example["snippet"] for example in group])


# Play the three saved sections with optional pauses for presentation.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-pause", action="store_true", help="Show all three sections at once.")
    args = parser.parse_args()
    sample_file = Path(__file__).with_name("demo_samples.json")
    sample = json.loads(sample_file.read_text(encoding="utf-8"))

    def advance():
        if not args.no_pause:
            input("\nPress Enter to continue...")
        print()

    show_predictions(sample)
    advance()
    show_results()
    advance()
    show_selections(sample["selections"])


if __name__ == "__main__":
    main()
