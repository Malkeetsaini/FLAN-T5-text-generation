# Question Answering using FLAN-T5 Small

This project fine-tunes Google's FLAN-T5 Small model on a custom Question-Answer dataset stored in a CSV file.

The model learns to generate answers based on input questions and can later predict answers for unseen questions.

---

## Project Structure

```text
qa_flan_t5/
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── configs/
│   └── config.py
│
├── datasets/
│   ├── __init__.py
│   └── qa_dataset.py
│
├── models/
│   ├── __init__.py
│   └── flan_t5.py
│
├── train.py
├── inference.py
├── requirements.txt
├── README.md
│
└── saved_model/
```

---

## Dataset Format

The CSV file must contain two columns:

```csv
question,answer
What is AI?,Artificial Intelligence is the simulation of human intelligence.
What is Python?,Python is a programming language.
What is Machine Learning?,Machine Learning is a subset of AI.
```

Required columns:

* question
* answer

---

## Model

Pretrained Model:

```text
google/flan-t5-small
```

This model is instruction-tuned and performs well on Question Answering tasks with limited computational resources.

---

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd qa_flan_t5
```

Create virtual environment:

```bash
python -m venv venv
```

Activate environment:

Linux/Mac:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Requirements

```bash
torch
transformers
datasets
accelerate
sentencepiece
pandas
scikit-learn
```

Install manually:

```bash
pip install torch transformers datasets accelerate sentencepiece pandas scikit-learn
```

---

## Configuration

Edit:

```text
configs/config.py
```

Example:

```python
MODEL_NAME = "google/flan-t5-small"

MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 128

BATCH_SIZE = 4
EPOCHS = 5

LEARNING_RATE = 2e-5

MODEL_SAVE_PATH = "saved_model"
```

---

## Training

Place your training data inside:

```text
data/train.csv
```

Run training:

```bash
python train.py
```

Expected output:

```text
Epoch 1/5 Loss=1.85
Epoch 2/5 Loss=1.22
Epoch 3/5 Loss=0.81
Epoch 4/5 Loss=0.52
Epoch 5/5 Loss=0.35
Model Saved
```

The trained model will be stored in:

```text
saved_model/
```

---

## Inference

Run:

```bash
python inference.py
```

Example:

```text
Question:
What is AI?

Predicted Answer:
Artificial Intelligence is the simulation of human intelligence.
```

---

## Improving Results

FLAN-T5 performs better when using instruction prefixes.

Training:

```python
question = "answer question: " + question
```

Inference:

```python
question = "answer question: " + user_question
```

This aligns with FLAN-T5's instruction-tuning objective.

---

## Hardware Requirements

Minimum:

* CPU
* 4 GB RAM

Recommended:

* 8 GB+ RAM
* NVIDIA GPU with CUDA support

---

## Future Improvements

### Validation Dataset

Split data into:

```text
train.csv
validation.csv
test.csv
```

Monitor validation loss during training.

### Hugging Face Trainer API

Replace manual training loop with:

```python
Trainer
Seq2SeqTrainer
```

for easier training and evaluation.

### Evaluation Metrics

Add:

* BLEU Score
* ROUGE Score
* Exact Match Accuracy

### Model Checkpoints

Save best model based on validation loss.

### Mixed Precision Training

Enable FP16 training when using GPU.

---

## Example Use Cases

* FAQ Bots
* Customer Support Automation
* Knowledge Base Question Answering
* Educational Assistants
* Internal Company Chatbots

---

## License

MIT License

---

## Author

Malkeet Singh
