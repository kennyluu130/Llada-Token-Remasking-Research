import os
import importlib.util
from datasets import load_dataset
from collections import Counter


def load_generated_function(file_path, function_name):
    """Dynamically import the generated Python file and return the function."""
    spec = importlib.util.spec_from_file_location("generated_module", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, function_name):
        raise AttributeError(f"Function '{function_name}' not found in {file_path}")
    return getattr(module, function_name)


def run_humaneval_test(file_path, sample):
    """Run HumanEval test for a single sample."""
    if not os.path.exists(file_path):
        return False, f"❌ Missing file for {sample['task_id']}", "Missing file"

    function_name = sample["entry_point"]

    try:
        generated_function = load_generated_function(file_path, function_name)
    except Exception as e:
        return False, f"❌ Load error {sample['task_id']}: {e}", "Load error"

    test_namespace = {}
    exec(sample["test"], test_namespace)

    if "check" not in test_namespace:
        return False, f"❌ No 'check' function for {sample['task_id']}", "No check function"

    try:
        test_namespace["check"](generated_function)
        return True, f"✅ Passed {sample['task_id']}", "Passed"
    except AssertionError:
        return False, f"❌ Failed {sample['task_id']}", "Assertion failed"
    except Exception as e:
        return False, f"❌ Error {sample['task_id']}: {e}", "Runtime error"


if __name__ == "__main__":
    dataset = load_dataset("openai_humaneval")["test"]

    total_tests = len(dataset)
    passed = 0
    failed_tasks = []
    error_counts = Counter()

    # Open results file for writing
    with open("results.txt", "w", encoding="utf-8") as log_file:

        for idx, sample in enumerate(dataset):
            # ✅ use safe filenames like HumanEval_0.py
            file_name = sample["task_id"].replace("/", "_") + ".py"
            file_path = os.path.join("generated", file_name)

            success, message, error_type = run_humaneval_test(file_path, sample)

            line = f"[{idx+1}/{total_tests}] {message}"
            print(line)
            log_file.write(line + "\n")

            error_counts[error_type] += 1

            if success:
                passed += 1
            else:
                failed_tasks.append(sample["task_id"])

        accuracy = 100.0 * passed / total_tests
        summary = (
            "\n===== SUMMARY =====\n"
            f"✅ Passed: {passed}/{total_tests} ({accuracy:.2f}%)\n"
        )

        # Add breakdown of errors
        summary += "\nError Breakdown:\n"
        for error_type, count in error_counts.items():
            pct = 100.0 * count / total_tests
            summary += f"- {error_type}: {count} ({pct:.2f}%)\n"

        print(summary)
