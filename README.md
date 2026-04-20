# IT Ticket Classification

A machine learning project that automatically classifies IT support tickets into categories based on their text content.

## Overview

Given the text of an IT support ticket, the model predicts which category it belongs to. This helps route tickets to the right team automatically.

**Categories:** Hardware, Access, Miscellaneous, HR Support, Purchase, Administrative rights, Storage, Internal Project, Support.

## Models Trained

Both classical machine learning and deep learning approaches were explored.

**Classical ML (with TF-IDF features and randomized hyper-parameter search):**

| Model | Accuracy | F1 (macro) |
|---|---|---|
| Logistic Regression | 84.3% | 85.3% |
| SVM (RBF kernel) | 83.9% | 85.1% |
| KNN | 76.3% | 76.0% |

**Deep Learning (PyTorch):**
- CNN
- LSTM with Attention
- Hybrid CNN + LSTM

## Project Structure

```
IT-ticket-classification/
└── IT-ticket-classification_Collab_Notebooks/
    ├── Data/              # Datasets (raw, processed, vectorized)
    ├── notebooks/
    │   ├── Data/          # Data exploration, preprocessing, TF-IDF vectorization
    │   ├── KNN/           # KNN training and analysis
    │   ├── Logistic regression/
    │   ├── SVM/
    │   └── DL/            # PyTorch CNN / LSTM / Hybrid
    ├── models/            # Saved trained models (.pkl, .pth)
    ├── plots/             # Confusion matrices, hyper-parameter plots
    └── results/           # JSON metrics for each model
```

## Setup

Clone the repo (Git LFS is required to download the datasets and models):

```bash
# Install Git LFS once (https://git-lfs.com)
git lfs install

# Clone
git clone https://github.com/YOUR-USERNAME/IT-ticket-classification.git
cd IT-ticket-classification
```

Create a virtual environment and install dependencies:

```bash
python -m venv env
source env/bin/activate        # On Windows: env\Scripts\activate
pip install -r requirements.txt
```

Download the NLTK data needed for preprocessing:

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

## Usage

The notebooks are meant to be run in order:

1. `notebooks/Data/01_data_exploration.ipynb` — explore the raw dataset
2. `notebooks/Data/02_preprocessing.ipynb.ipynb` — clean and preprocess text
3. `notebooks/Data/03_Vectorizer.ipynb` — build the TF-IDF vectorizer
4. Train any model: `notebooks/KNN/`, `notebooks/SVM/`, `notebooks/Logistic regression/`, or `notebooks/DL/`

Launch Jupyter:

```bash
jupyter notebook
```

> **Note:** The notebooks were originally written in Google Colab. Some cells reference `/content/drive/...` paths — change those to local paths (e.g., `Data/tickets_dataset.csv`) when running locally.

## Tech Stack

- **Python 3** — scikit-learn, PyTorch, NLTK, pandas, numpy
- **Jupyter notebooks** for experimentation
- **TF-IDF** for classical ML features
- **PyTorch** for deep learning models

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details..
