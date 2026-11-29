import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ==================================================================================================================
# Training Parameters
# ==================================================================================================================

BASE_MODEL_NAME = "bert-base-uncased"
MODEL_FOLDER = Path(__file__).resolve().parent / "imdb_tuned_bert"
EVALUATION_FOLDER = Path(__file__).resolve().parent / "evaluation_outputs"
EVALUATION_FILE = EVALUATION_FOLDER / "evaluation_metrics.json"
LOSS_CURVE_FILE = EVALUATION_FOLDER / "loss_curve.png"
RANDOM_SEED = 42
BATCH_SIZE = 16
EPOCHS = 5
MAX_LENGTH = 256
LEARNING_RATE = 2e-5

# ==================================================================================================================
# Data Ingest & Preprocessing
# ==================================================================================================================

def tokenize_reviews(dataset, tokenizer):
    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    tokenized_dataset = dataset.map(tokenize_batch, batched=True)
    tokenized_dataset = tokenized_dataset.remove_columns("text")
    tokenized_dataset.set_format(type="torch", columns=tokenizer.model_input_names + ["label"])
    return tokenized_dataset


def obtain_and_prepare_data():
    print(
        "[Step 2.1 of 5] Loading the IMDb dataset from Hugging Face...",
        flush=True,
    )
    imdb_dataset = load_dataset("imdb")

    print(
        "[Step 2.2 of 5] Splitting the training data into training and validation sets...",
        flush=True,
    )
    train_and_validation = imdb_dataset["train"].train_test_split(
        test_size=0.1, 
        seed=RANDOM_SEED, 
        stratify_by_column="label"
   )

    print(
        f"[Step 2.3 of 5] Loading the {BASE_MODEL_NAME} tokenizer...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    print("[Step 2.4 of 5] Tokenizing reviews...", flush=True)
    train_data = tokenize_reviews(train_and_validation["train"], tokenizer)
    validation_data = tokenize_reviews(train_and_validation["test"], tokenizer)
    test_data = tokenize_reviews(imdb_dataset["test"], tokenizer)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

    print(
        f"[Step 2.5 of 5] Data is ready: {len(train_data)} training reviews, "+
        f"{len(validation_data)} validation reviews, {len(test_data)} test reviews.",
        flush=True,
    )
    return train_loader, validation_loader, test_loader, tokenizer

# ==================================================================================================================
# BERT Fine Tuning
# ==================================================================================================================

def fine_tune_bert(train_loader, validation_loader, tokenizer, device, evaluation_results):
    print(
        f"[Step 3.1 of 5] Loading {BASE_MODEL_NAME} with a "
        "two-class sentiment classifier...",
        flush=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL_NAME, num_labels=2).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    best_validation_f1 = -1.0
    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

    print(
        f"[Step 3.2 of 5] Fine-tuning for {EPOCHS} epoch(s). The progress bar shows the current training loss.",
        flush=True,
    )
    training_losses = []
    validation_losses = []
    for epoch in range(EPOCHS):
        model.train()
        total_training_loss = 0.0
        training_example_count = 0
        training_progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for batch in training_progress:
            labels = batch.pop("label").to(device)
            inputs = {name: tensor.to(device) for name, tensor in batch.items()}

            optimizer.zero_grad()
            outputs = model(**inputs, labels=labels)
            outputs.loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            total_training_loss += outputs.loss.item() * batch_size
            training_example_count += batch_size
            training_progress.set_postfix(loss=f"{outputs.loss.item():.4f}")

        epoch_training_loss = total_training_loss / training_example_count
        training_losses.append(epoch_training_loss)
        print(f"  Training loss: {epoch_training_loss:.4f}", flush=True)

        print(
            f"[Step 3.3 of 5] Epoch {epoch + 1} finished. "
            "Checking validation performance...",
            flush=True,
        )
        validation_metrics = evaluate_model(model, validation_loader, device)
        validation_losses.append(validation_metrics["loss"])
        print_metrics(f"Validation results after epoch {epoch + 1}", validation_metrics)
        evaluation_results["validation"].append(
            {
                "epoch": epoch + 1,
                "training_loss": epoch_training_loss,
                **metrics_for_file(validation_metrics),
            }
        )
        save_evaluation_results(evaluation_results)
        save_loss_curve(training_losses, validation_losses)

        if validation_metrics["f1"] > best_validation_f1:
            best_validation_f1 = validation_metrics["f1"]
            model.save_pretrained(MODEL_FOLDER)
            tokenizer.save_pretrained(MODEL_FOLDER)
            print(f"[Step 3.4 of 5] Saved the best model so far to {MODEL_FOLDER}", flush=True)

# ==================================================================================================================
# Evaluation
# ==================================================================================================================

def evaluate_model(model, data_loader, device):
    model.eval()
    all_labels = []
    all_predictions = []
    total_loss = 0.0
    total_example_count = 0

    with torch.no_grad():
        for batch in data_loader:
            labels = batch.pop("label").to(device)
            inputs = {name: tensor.to(device) for name, tensor in batch.items()}
            outputs = model(**inputs, labels=labels)

            batch_size = labels.size(0)
            total_loss += outputs.loss.item() * batch_size
            total_example_count += batch_size
            predictions = outputs.logits.argmax(dim=1)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_predictions, 
        average="binary", 
        zero_division=0
    )

    return {
        "loss": total_loss / total_example_count,
        "accuracy": accuracy_score(all_labels, all_predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": confusion_matrix(all_labels, all_predictions),
    }


def print_metrics(title, metrics):
    print(f"\n{title}")
    print(f"  Loss:                 {metrics['loss']:.4f}")
    print(f"  Accuracy:             {metrics['accuracy']:.4f}")
    print(f"  Positive precision:   {metrics['precision']:.4f}")
    print(f"  Positive recall:      {metrics['recall']:.4f}")
    print(f"  Positive F1:          {metrics['f1']:.4f}")
    print("  Confusion matrix (rows=true, columns=predicted):")
    print(metrics["confusion_matrix"])


def metrics_for_file(metrics):
    return {
        "loss": float(metrics["loss"]),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
    }


def save_evaluation_results(evaluation_results):
    EVALUATION_FOLDER.mkdir(parents=True, exist_ok=True)
    with EVALUATION_FILE.open("w", encoding="utf-8") as output_file:
        json.dump(evaluation_results, output_file, indent=2)
        output_file.write("\n")


def save_loss_curve(training_losses, validation_losses):
    EVALUATION_FOLDER.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(training_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, training_losses, marker="o", label="Training loss")
    plt.plot(epochs, validation_losses, marker="o", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.xticks(list(epochs))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(LOSS_CURVE_FILE, dpi=150)
    plt.close()

# ==================================================================================================================
# Main
# ==================================================================================================================

def main():
    
    # Step 1: Initialize random seeds, activate device, and stage evaluation results file
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Step 1 of 5] Using device: {device}", flush=True)

    evaluation_results = {"validation": [], "test": None}
    save_evaluation_results(evaluation_results)

    # Step 2: Obtain and prepare the IMDb dataset
    train_loader, validation_loader, test_loader, tokenizer = obtain_and_prepare_data()

    # Step 3: Fine-tune BERT on the IMDb training data and evaluate on the validation set
    fine_tune_bert(train_loader, validation_loader, tokenizer, device, evaluation_results)

    # Step 4: Load the best saved model and evaluate on the test set
    print("[Step 4 of 5] Loading the best saved model for final test evaluation...", flush=True)
    best_model = AutoModelForSequenceClassification.from_pretrained(MODEL_FOLDER).to(device)
    test_metrics = evaluate_model(best_model, test_loader, device)
    print_metrics("Held-out IMDb test results", test_metrics)
    evaluation_results["test"] = metrics_for_file(test_metrics)

    # Step 5: Save the final evaluation results
    save_evaluation_results(evaluation_results)
    print(
        f"\n[Step 5 of 5] Finished. The fine-tuned model is saved in "
        f"{MODEL_FOLDER}. Evaluation outputs are saved in {EVALUATION_FOLDER}",
        flush=True,
    )

# ==================================================================================================================

if __name__ == "__main__":
    main()