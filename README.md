## Bullshit Detector: AI-Powered Misinformation Filter

An NLP-based tool designed to analyze news headlines and suspicious paragraphs to detect patterns of misinformation, clickbait, and sensationalism.  
This project leverages state-of-the-art Transformer architecture via the Hugging Face library to provide confidence-weighted verdicts on text legitimacy.

---

##  Overview

In the era of information overload, distinguishing between credible journalism and *"bullshit"* (low-effort, misleading, or AI-generated spam) is a challenge.  
This tool acts as a first line of defense, using the **RoBERTa** model to identify linguistic *red flags* such as:

- Curiosity gaps  
- Emotional hyperbole  
- Vague pronouns  

---

##  Key Features

- **High-Confidence Flagging**  
  Uses an **85% probability threshold** to reduce false positives.

- **Uncertainty Handling**  
  Detects when text is borderline and advises manual fact-checking.

- **Transformer-Based**  
  Uses a bidirectional encoder to understand context better than simple keyword filters.

---

##  Technical Architecture

This project is built using the **Hugging Face text-classification pipeline**.

###  The Model: RoBERTa

We utilize **`roberta-base-openai-detector`**.  
Unlike standard BERT, RoBERTa is trained on larger datasets with **dynamic masking**, making it superior at recognizing subtle syntactic patterns found in human-written vs. synthetic or low-quality text.

---

###  The Softmax Distribution

The model outputs raw *logits*, which are transformed into a probability distribution.  
The tool only provides a definitive verdict if one label dominates the distribution significantly.

$$P(y_i | x) = \frac{e^{z_i}}{\sum_{j} e^{z_j}}$$


---

##  Getting Started

### Prerequisites

- Python 3.8+  
- `transformers` library  
- `torch` (PyTorch)

### Installation

```bash
pip install transformers torch
```

### Usage

Run the script and enter any headline when prompted:

```bash
python bullshit_detector.py
```

---

##  Sample Verdicts

| Input Text | AI Verdict | Confidence | Rationale |
|-----------|-----------|------------|-----------|
| NASA launches Artemis II mission. | Likely Legitimate | 98.4% | Objective language, specific entities |
| You won't believe this secret! | Detected Bullshit | 99.1% | Curiosity gap, sensationalism |
| Economic shifts may impact trade. | Uncertain | 62.0% | Formal style but potentially vague |

---

##  Future Roadmap

- **Highlighting Layer**  
  Integrate SHAP or LIME to highlight which words (e.g., *"shocking"*) triggered the score.

- **Batch Processing**  
  Add support for analyzing entire `.csv` or `.json` datasets of news feeds.

- **Multi-Model Ensemble**  
  Combine RoBERTa with a Fact-Checker API to verify data against real-time news databases.

---

##  License

Distributed under the **MIT License**.  
See `LICENSE` for more information.
