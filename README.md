# 🕵️‍♂️ AI Named Entity Recognition (NER) System

## 📌 Project Overview
This project focuses on building an intelligent **Named Entity Recognition (NER)** pipeline. The goal is to automatically extract and classify entities from unstructured text into four categories:
- **PER:** Persons
- **ORG:** Organizations
- **LOC:** Locations
- **MISC:** Miscellaneous (Nationalities, Events, etc.)

## 🧠 Architectural Progression
Instead of just jumping to the latest technology, this project documents the evolution of NLP architectures. I built and evaluated four different models to understand their strengths and limitations in context retention:

1. **Baseline LSTM:** A standard recurrent neural network for sequence processing.
2. **BiLSTM:** Upgraded to read sentences bidirectionally, improving context awareness.
3. **BiLSTM + CRF:** (Conceptual) Attempted to add a Conditional Random Field layer to enforce logical IOB tagging transitions.
4. **Fine-Tuned Transformer (DistilBERT):** The final, State-of-the-Art approach. I fine-tuned a pre-trained `distilbert-base-uncased` model using HuggingFace and PyTorch. Transformers natively handle long-range dependencies and context, eliminating the need for complex CRF layers.

## ⚙️ Tech Stack
- **Deep Learning Frameworks:** TensorFlow/Keras (for RNNs) & PyTorch (for the Transformer).
- **NLP Libraries:** HuggingFace `transformers`, `datasets`.
- **Dataset:** CoNLL-2003 (IOB Format).
- **Deployment Interface:** Gradio.

## 🚀 How to Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/MohamedMigo/NER_Transformer_Project.git](https://github.com/MohamedMigo/NER_Transformer_Project.git)
   cd NER_Transformer_Project
   Install dependencies:
   pip install -r requirements.txt
   Run the Gradio App:
   python app.py