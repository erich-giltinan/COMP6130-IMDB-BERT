# IMDb Sentiment Classification with BERT

Fine-tune `bert-base-uncased` to classify IMDb movie reviews as negative (0) or positive (1). The script reserves 10% of the labeled training split for validation, saves the epoch with the best positive-class F1 score, and reports final metrics on the separate test split.

## Project files

- `fine_tuning_bert.py` — data preparation, BERT fine-tuning, and evaluation.
- `demo.py` — interactive comparison of two sentiment models.
- `requirements.txt` — Python dependencies.
- The fine-tuned model created by `fine_tuning_bert.py` is saved to `imdb_tuned_bert\`.

## Python Environment Setup

This project was developed and tested using **Python 3.12**.

### Create Virtual Environment

```powershell
py -3.12 -m venv C:\Code\Venvs\imdb-bert

& C:\Code\Venvs\imdb-bert\Scripts\Activate.ps1

python -m pip install --upgrade pip
```

### Install CUDA-Enabled PyTorch
**Special Note:** Python 3.15 is not currently recommended for this project due to package compatibility issues with some machine learning libraries. The `requirements.txt` file intentionally excludes PyTorch so that each developer can install the appropriate CUDA-enabled build for their system.

```powershell
python -m pip install torch torchvision==0.24.0 torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### Verify GPU Access

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```
Expected output:

```text
True
<<The name of your GPU>>
```

### Install Project Dependencies

```powershell
python -m pip install -r requirements.txt
```

If `False` is returned, verify that the NVIDIA driver is installed correctly and that the CUDA-enabled PyTorch build was installed.

## Fine Tuning

With the environment activated, run:

```powershell
python fine_tuning_bert.py
```

The defaults fine-tune all BERT layers for two epochs, with a sequence length of 256 and batch size of 8. The script uses CUDA when available; otherwise it runs on CPU. **A GPU is strongly recommended.**

The first run downloads the IMDb dataset, tokenizer, and pretrained checkpoint from Hugging Face. The split contains 22,500 training reviews, 2,500 validation reviews, and 25,000 test reviews. The script reports accuracy, positive-class precision, recall, F1, and a confusion matrix for validation and test. The JSON output contains these metrics and loss for each validation epoch and the final held-out test evaluation, including average training loss per epoch.

## Interactive model comparison

### Training Metrics and Visuals
- Evaluation metrics are saved to `evaluation_outputs\evaluation_metrics.json`; the script creates the output folder and updates the file after each validation and test evaluation. A new training run replaces the previous metrics file.
- A chart is created `evaluation_outputs\loss_curve.png`, plotting average training loss and validation loss by epoch.

### Interactive Demo
After training, start the demo:

```powershell
python demo.py
```

Enter a movie review and press Enter to see each model's sentiment prediction and class scores. Type `quit` to end the demo.

The baseline is `textattack/bert-base-uncased-SST-2`, a BERT-base model fine-tuned for sentiment on SST-2. It is not raw `bert-base-uncased`: raw BERT does not have a trained sentiment-classification head, so its sentiment confidence scores would not be meaningful. The demo downloads the baseline checkpoint the first time it is run.
