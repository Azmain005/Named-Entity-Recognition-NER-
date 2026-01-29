# NER Model Comparison Project

This project trains and compares multiple recurrent neural network architectures for sentence-level Named Entity Recognition (NER):

- RNN
- LSTM
- GRU
- BiLSTM

It includes a full end-to-end pipeline (data loading → preprocessing → training/tuning → evaluation → plots/reports) and a LaTeX report that compiles into a PDF summarizing results.

## Project structure

```text
ner_model_comparison_project/
  main.py
  requirements.txt
  data/
    Dataset_B_Tag_train.csv
    Dataset_B_Tag_test.csv
  src/
    config.py
    data_utils.py
    models.py
    tuning.py
    training.py
    evaluation.py
    viz.py
  outputs/                      # generated results
    eda/                         # dataset exploration plots + stats
    models/                      # best checkpoints per model
    plots/                       # training curves, per-tag F1, comparison chart
    reports/                     # classification reports + confusion matrices
    tuning/                      # grid search trial logs
  model_comparison_report.tex    # LaTeX report (PDF is generated when compiled)
```

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Windows (cmd):        .venv\Scripts\activate.bat
# macOS/Linux:          source .venv/bin/activate

pip install -r requirements.txt
```

## Run the full pipeline

From the project root:

```bash
python main.py
```

This will:

1. Load the training and test CSVs
2. Create a validation split from the training data
3. Produce EDA plots and basic dataset statistics
4. Build vocabularies and pad/truncate sequences
5. Optionally run a small hyperparameter grid search per model
6. Train RNN/LSTM/GRU/BiLSTM and save best checkpoints
7. Evaluate on the held-out test set (token-level, excluding padding)
8. Save plots and reports under `outputs/`

## Run with custom dataset paths

If your CSVs are not in `data/`:

```bash
python main.py --train_csv path/to/Dataset_B_Tag_train.csv --test_csv path/to/Dataset_B_Tag_test.csv
```

Or if both files are in one folder:

```bash
python main.py --data_dir path/to/data_folder
```

## Useful options

- Skip hyperparameter tuning (faster):

  ```bash
  python main.py --no_tune
  ```

- Run only a subset of models:

  ```bash
  python main.py --models rnn,lstm
  ```

- Limit max sequence length (truncate/pad):

  ```bash
  python main.py --max_len 80
  ```

- Use one-hot labels instead of sparse labels:

  ```bash
  python main.py --categorical
  ```

## Outputs

After running `python main.py`, check these key artifacts:

- `outputs/model_comparison.csv`: overall comparison table (Accuracy, Macro F1, Weighted F1)
- `outputs/results.json`: metrics dictionary for each model
- `outputs/plots/model_comparison.png`: comparison plot
- `outputs/plots/*_training_history.png`: training/validation loss + accuracy curves
- `outputs/plots/*_per_tag_f1.png`: per-tag F1 bar plots
- `outputs/reports/*_classification_report.txt`: full classification reports (per-tag precision/recall/F1)
- `outputs/reports/*_confusion_matrix*.png`: confusion matrices (all tags and entities-only)
- `outputs/tuning/tuning_*.csv`: hyperparameter tuning trial logs
- `outputs/eda/*`: dataset EDA plots, stats, and annotated examples

## Generate the PDF report (LaTeX)

The LaTeX source is in `model_comparison_report.tex` (project root). To compile it:

```bash
pdflatex -interaction=nonstopmode -halt-on-error model_comparison_report.tex
pdflatex -interaction=nonstopmode -halt-on-error model_comparison_report.tex
```

This produces `model_comparison_report.pdf` in the project root.

## Notes

- Evaluation is token-level and excludes padding tokens.
- The macro-F1 may look lower than accuracy because the dataset is heavily dominated by the `O` tag.
