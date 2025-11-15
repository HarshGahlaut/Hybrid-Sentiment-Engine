# Hybrid-Sentiment-Analysis-Engine
### 🚀 A Flexible, High-Accuracy Sentiment Classification Framework
A high-accuracy hybrid sentiment analysis engine achieving a 90% F1 score by combining classical ML and transformer-based deep learning. Fully dataset-agnostic, it allows you to upload any text dataset and define custom sentiment labels (e.g., positive/negative, good/bad, helpful/unhelpful). Built with a modular, production-ready pipeline for preprocessing, training, evaluation, and model export, this project offers a scalable and flexible approach to real-world NLP classification.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Transformers](https://img.shields.io/badge/HF-Transformers-green)
![Model](https://img.shields.io/badge/Model-DistilBERT-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

<br>

## 📘 Project Highlights

The notebook is designed to be highly interactive and educational:

- **Step-by-step execution:**  
  Each cell demonstrates a clear phase of the workflow — preprocessing, training, evaluation, and inference — making it easy to follow, learn from, and modify.

- **Sample outputs for clarity:**  
  Intermediate results (cleaned text, tokenization previews, predictions, metrics) are displayed throughout to help users understand how the model processes data.

- **Automatic visualization:**  
  After every dataset analysis, the notebook generates a clean **bar graph** summarizing predictions.  
  This visualization can be used directly in presentations, documentation, or reporting.
  
<br>

## 📂 Repository Structure
> The project is organized to separate classical ML artifacts, transformer checkpoints, 
> and the main notebook for reproducibility and easy navigation.

- **sentiment_analysis_model.ipynb** — Main training + evaluation notebook  
- **requirements.txt** — Project dependencies  
- **artifacts/** — Classical ML artifacts (TF-IDF, LogReg, metrics, etc.)  
- **Hosted Model** — DistilBERT Sentiment Classifier  
The full fine-tuned model is hosted on Hugging Face due to size limits:
https://huggingface.co/HarshGahlaut/distilb-sentiment-best



## Quick Start
```bash
git clone https://github.com/<your-username>/Hybrid-Sentiment-Engine
cd Hybrid-Sentiment-Engine
pip install -r requirements.txt
jupyter notebook sentiment_analysis_model.ipynb
```
<br>

## How the Pipeline Works
1. **Load Dataset**  
   Load IMDb by default or upload your own CSV/JSON/text dataset.

2. **Preprocess Text**  
   - HTML-safe cleaning  
   - Unicode normalization  
   - Lowercasing + punctuation handling  
   - spaCy lemmatization (with fallback)

3. **Train Classical Model**  
   - TF-IDF vectorization  
   - Logistic Regression classifier  
   - Saves model + vectorizer inside `artifacts/`

4. **Train Transformer Model (DistilBERT)**  
   - Tokenize dataset with HuggingFace tokenizer  
   - Fine-tune DistilBERT using the Trainer API  
   - Save best checkpoint to `distilb_sentiment_best/`

5. **Evaluate Performance**  
   - F1 score, accuracy, precision, recall  
   - Compare classical vs transformer performance

6. **Export Models**  
   - `.joblib` files for classical ML  
   - Full HuggingFace folder for DistilBERT  
   - Ready for inference in any Python environment
  

<br>

## Model Performance
| Model                       | F1 Score | Notes                     |
|----------------------------|----------|---------------------------|
| DistilBERT Transformer     | ~90%     | Best accuracy + semantics |
| TF-IDF + Logistic Regression | ~87%     | Strong lightweight baseline |


<br>

## Using the Hosted Transformer Model

Load the model directly from Hugging Face:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "HarshGahlaut/distilb-sentiment-best"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
```

<br>

## Custom Dataset Requrement
You can use any text dataset as long as it contains:
- **Reviews** 

Custom labels are fully supported in the UI input box when the cell is executed, such as:
- positive / negative  
- good / bad  
- toxic / clean  
- any domain-specific categories  

The model automatically adapts to your dataset with minimal changes.




