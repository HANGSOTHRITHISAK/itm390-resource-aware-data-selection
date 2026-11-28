# Terminal demonstration of recorded ITM 390 experiments.
import argparse
import json
from pathlib import Path
from shutil import get_terminal_size
from textwrap import fill

ROOT = Path(__file__).resolve().parent
WIDTH = min(88, max(40, get_terminal_size((88, 24)).columns - 1))
OUTCOMES = {
    "fine_tuning_fix": "Fine-tuning improves the answer",
    "both_correct": "Both models correct",
    "both_incorrect": "Both models incorrect",
    "regression": "Fine-tuned model regresses",
}


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def heading(title):
    print("\n" + "=" * WIDTH)
    print(title)
    print("=" * WIDTH)


def paragraph(text, indent=""):
    for line in text.splitlines():
        print(fill(line, width=WIDTH, initial_indent=indent,
                   subsequent_indent=indent, break_long_words=False,
                   break_on_hyphens=False, replace_whitespace=False))


def pause(message, interactive):
    if interactive:
        input(f"\nPress Enter to {message}...")


# Replay the original responses and recorded grading decisions.
def show_example(case, interactive):
    heading(f"GSM8K test example #{case['test_index']}")
    paragraph(case["question"])
    print(f"\nReference answer: {case['reference']}")
    pause("show the base model response", interactive)

    for key, label in (("base", "Base model"),
                       ("random-a", "Fine-tuned model (Random-A)")):
        if key == "random-a":
            pause("show the fine-tuned response", interactive)
        result = case[key]
        print(f"\n{label}")
        print("-" * WIDTH)
        paragraph(result["generated"], "  ")
        answer = result["prediction"]
        answer = "No answer extracted" if answer is None else answer
        verdict = "CORRECT" if result["correct"] else "INCORRECT"
        print(f"\n  Scored answer: {answer} | {verdict}")
        limit = " (maximum output length reached)" if result["generation_cap"] else ""
        print(f"  Generated tokens: {result['output_tokens']}{limit}")
    print(f"\nOutcome: {OUTCOMES[case['outcome']]}")


# Display complete training questions, one selection method at a time.
def show_selections(examples, interactive):
    heading("How the training data was selected")
    print("First two recorded selections from each displayed run.")
    rules = {
        "Random": "Shuffle the pool and select examples to the token target.",
        "MiniLM Coverage": "Group question embeddings into clusters and select across clusters in turn.",
        "Adapted RDS+": "Select the most similar unused training example for each target in turn.",
    }
    for method, explanation in rules.items():
        group = [e for e in examples if e["method"] == method]
        print(f"\n{method} | Run: {group[0]['run']}")
        print("-" * WIDTH)
        paragraph(explanation)
        for example in group:
            print(f"\n  Example {example['selection_position']} - {example['detail']}")
            paragraph(example["question"], "  ")
        if method != "Adapted RDS+":
            pause("continue to the next method", interactive)
    print("\nCosine similarity compares vector directions, not answer accuracy.")


# Read aggregate results from the existing research summaries.
def show_results(summary):
    heading("Official GSM8K test results")
    print(f"Test questions: {summary['test_questions']:,}\n")
    print(f"{'Method':<20} {'Accuracy':>10} {'Select + train':>16}")
    print("-" * 48)
    print(f"{'Base model':<20} {summary['base_accuracy']:>10.2%} {'-':>16}")
    for key, label in (("random", "Random"), ("minilm", "MiniLM Coverage"),
                       ("rds-plus", "Adapted RDS+")):
        accuracy = summary["methods"][key]["mean_accuracy"]
        minutes = summary["methods"][key]["mean_minutes"]
        runtime = f"{minutes:.2f} min"
        print(f"{label:<20} {accuracy:>10.2%} {runtime:>16}")
    print("\nFine-tuned values are means across three runs.")
    print("Runtime includes selection and training setup/save, not evaluation.")
    paragraph("Random was fastest. MiniLM had a slightly higher mean accuracy, "
              "with only three runs per method.")


def choose_example(cases):
    heading("Choose a recorded test example")
    print("Illustrative cases, not a representative accuracy sample.\n")
    for case in cases:
        print(f"  {case['test_index']:>3}  {OUTCOMES[case['outcome']]}")
    print("\n  B    Back to main menu")
    while True:
        choice = input("\nEnter test index: ").strip().lower()
        if choice == "b":
            return
        case = next((c for c in cases if str(c["test_index"]) == choice), None)
        if case is not None:
            show_example(case, True)
            pause("return to the menu", True)
            return
        print("Choose one of the listed indices, or B to go back.")


def main():
    parser = argparse.ArgumentParser(description="Replay recorded ITM 390 experiments.")
    parser.add_argument("--no-pause", action="store_true", help="Print all sections without interaction.")
    parser.add_argument("--example", type=int, metavar="INDEX", help="Show one GSM8K test index.")
    args = parser.parse_args()
    samples = read_json(Path(__file__).stem.replace("demo", "demo_samples", 1) + ".json")
    cases = samples["test_examples"]
    heading("ITM 390 | Resource-Aware Data Selection")
    print("Qwen3-0.6B | LoRA fine-tuning")
    print("Recorded experimental results - no live inference.")

    if args.example is not None:
        case = next((c for c in cases if c["test_index"] == args.example), None)
        if case is None:
            parser.error("Available test indices: " + ", ".join(str(c["test_index"]) for c in cases))
        show_example(case, not args.no_pause)
        return

    if args.no_pause:
        for case in cases:
            show_example(case, False)
        show_selections(samples["training_examples"], False)
        show_results(samples["results"])
        return

    while True:
        heading("Main menu")
        print("  1  Base vs. fine-tuned model")
        print("  2  Training data selection")
        print("  3  Accuracy and runtime")
        print("  0  Exit")
        choice = input("\nChoose an option: ").strip()
        if choice == "1":
            choose_example(cases)
        elif choice == "2":
            show_selections(samples["training_examples"], True)
            pause("return to the menu", True)
        elif choice == "3":
            show_results(samples["results"])
            pause("return to the menu", True)
        elif choice == "0":
            return
        else:
            print("Please choose 0, 1, 2 or 3.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nEnd of demonstration.")
