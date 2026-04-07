# Analysis of Error Mitigation in Code Generation by Large Language Diffusion Models

This research explores the behavior of **Large Language Diffusion Models (LLDMs)** during Python code generation, specifically focusing on a **remasking-based feedback loop** to decrease syntax errors during the iterative denoising process.

---

## Project Overview

Generative diffusion models for code often suffer from localized syntax failures. This project evaluates a targeted intervention: identifying syntax errors mid-generation and forcing the model to "re-try" specific tokens by remasking them and extending the diffusion steps.

### Method: Remasking & Rescheduling
The core logic relies on a feedback loop between the diffusion scheduler and a custom syntax validator:
1.  **Iterative Denoising:** The model generates Python code following standard diffusion trajectories.
2.  **Syntax Validation:** A lightweight parser, built with **Lark**, monitors the generation. It identifies specific lines that are definitively syntactically incorrect.
3.  **Refinement:** Upon detecting a faulty line, the system:
    * **Remasks** the tokens associated with that specific line.
    * **Adds steps** back to the unmasking schedule for those tokens.
4.  **Evaluation:** Refined outputs are compared against baseline generations using the **HumanEval** dataset.

---

## Technical Architecture

### 1. Syntax Checker (Lark)
Unlike heavy-duty compilers, the integrated syntax checker is optimized for speed and partial code analysis:
* **Granularity:** Operates on a line-by-line basis.
* **Logic:** It only triggers a remasking event if a line is **definitively** incorrect.
* **Scope:** Only the singular line identified as incorrect is remasked.

### 2. Evaluation Suite
* **`test_runner.py`:** A dedicated script that executes generated Python files within the HumanEval environment.
* **Dataset:** Utilizes the [Hugging Face HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) benchmark to measure functional correctness.

---

## Results & Findings

Our analysis identified that approximately **15% of total code generation errors** are syntax-based failures that remasking logic could potentially address.

| Metric | Result |
| :--- | :--- |
| **Syntax Error Reduction** | ~10% decrease compared to baseline |
| **Targetable Errors** | Identified ~15% of errors as remask-fixable |
| **Primary Trade-off** | Increased computational overhead due to re-adding steps |

### Observations & Limitations
* **Looping Risk:** There is a risk of the model failing the syntax checker repeatedly, potentially leading to infinite remasking loops.
* **Computational Overhead:** The process of re-adding steps increases inference time.
* **Precision:** While it reduced errors by ~10%, the method is constrained by the complexity of the "re-unmasking" trajectory.

---

## Repository (Built upon LLaDa)

* `test_runner.py`: The evaluation entry point for the HumanEval dataset.
* `generate_multiple.py`: Multiple generated Python files used to test baseline model behaviors.
* `generate_multiple_remasking.py`: Multiple generated Python files used to test model behaviors with remasking logic.
