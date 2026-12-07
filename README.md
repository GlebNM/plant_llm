# Plant Care LoRA

Fine-tuning and evaluation of Qwen3.5-4B for Russian plant-care questions.

## Notebooks

| Notebook | Task |
|---|---|
| [01 — Baseline](notebooks/01_qwen35_baseline.ipynb) | Generate answers to the 15 initial questions. |
| [02 — Evaluation questions](notebooks/02_qwen35_plant_care_pilot.ipynb) | Generate baseline answers to the 300 evaluation questions. |
| [04 — SFT](notebooks/04_qwen35_4b_plant_lora.ipynb) | Train a LoRA adapter on 800 examples and evaluate it on 200. |
| [05 — SFT answers](notebooks/05_qwen35_4b_lora_pilot.ipynb) | Generate answers to the 300 questions with the SFT adapter. |
| [06 — DPO](notebooks/06_qwen35_4b_plant_dpo.ipynb) | Train the SFT adapter for two more epochs on preference pairs. |

Run each notebook from top to bottom on a T4. In notebook 06, set `DATA_DIR`, `SFT_DIR` and `RUN_DIR` in the first configuration cell. The default is `PAIRS = 94`. Use `PAIRS = 130` for the larger training set. Both use eight validation pairs.

## Data preparation

The root scripts collect forum questions, annotate plant-care answers and prepare the SFT split. For DPO, [dpo_second_data.py](scripts/dpo_second_data.py) selects the questions, [dpo_label.py](scripts/dpo_label.py) ranks the answers, and [dpo_second_pairs.py](scripts/dpo_second_pairs.py) builds the training and validation pairs.

## Evaluation

[Evaluate SFT answers](scripts/evaluate.py) against question-specific criteria, or use [dpo_second_eval.py](scripts/dpo_second_eval.py) to compare SFT and DPO on clarification questions. [dpo_second_examples.py](scripts/dpo_second_examples.py) extracts examples for the report. [dpo_plots.py](scripts/dpo_plots.py) plots training loss and preference scores.

The original SFT evaluation used gpt-6.1-sol. The DPO clarification experiment used gpt-6.2-sol. The evaluation code is in [src/evaluation](src/evaluation).
