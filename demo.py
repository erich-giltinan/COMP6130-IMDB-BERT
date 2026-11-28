from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ================================================================================================================================================
# Training Parameters
# ================================================================================================================================================

BASELINE_MODEL_NAME = "textattack/bert-base-uncased-SST-2"
TUNED_MODEL_FOLDER = Path(__file__).resolve().parent / "imdb_tuned_bert"
MAX_LENGTH = 256
SENTIMENT_LABELS = ("Negative", "Positive")

# ================================================================================================================================================
# Demo Functions
# ================================================================================================================================================

def load_model(model_name, display_name, device):
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    if model.config.num_labels != 2:
        raise ValueError(f"{display_name} must have exactly two sentiment labels.")

    model.to(device)
    model.eval()
    return model


def predict_review(model, model_name, tokenizer, review, device):
    inputs = tokenizer(review, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}

    with torch.no_grad():
        probabilities = model(**inputs).logits.softmax(dim=1)[0]

    predicted_class = probabilities.argmax().item()
    print(f"\n{model_name}")
    print(f"  Predicted Sentiment:   {SENTIMENT_LABELS[predicted_class]}")
    print(f"  Prediction Confidence: {probabilities[predicted_class].item():.1%}")

# ================================================================================================================================================
# Main
# ================================================================================================================================================
    
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")


    tokenizer = AutoTokenizer.from_pretrained(TUNED_MODEL_FOLDER)
    baseline_model = load_model(
        BASELINE_MODEL_NAME,
        "BERT-base sentiment baseline (SST-2)",
        device,
    )
    tuned_model = load_model(
        str(TUNED_MODEL_FOLDER),
        "BERT fine-tuned on IMDb reviews",
        device,
    )

    print("\nEnter a movie review and press Enter to compare both models.")
    print("Type 'quit' to end the demo.")

    while True:
        print("=======================================================================")
        review = input("\nMovie review: ").strip()
        if review.lower() in ("quit", "exit"):
            print("Demo finished.")
            break
        if not review:
            print("Please enter some review text.")
            continue

        baseline_prediction = predict_review(
            baseline_model, "BERT-base SST-2 baseline", tokenizer, review, device
        )
        tuned_prediction = predict_review(
            tuned_model, "IMDb-fine-tuned BERT", tokenizer, review, device
        )

# ================================================================================================================================================

if __name__ == "__main__":
    main()
