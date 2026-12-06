# Pathology Image RAG

A multimodal Retrieval-Augmented Generation system for pathology visual question answering using **PathVQA**, **PLIP embeddings**, a **custom NumPy VectorDB**, **QA-level semantic retrieval**, and **Llama 3.1**.

The final system combines visual and semantic retrieval using adaptive score-level fusion, retrieves compact QA evidence, generates grounded answers, and abstains when retrieval confidence is low.

---

## Team Member and Contributions

### Jaaswand Kutre

- Designed and implemented the end-to-end pathology RAG pipeline
- Processed PathVQA and created image, description, and QA indexes
- Implemented PLIP image/text embeddings and a custom NumPy VectorDB
- Implemented image-only, vector-fusion, score-fusion, and QA-level retrieval
- Designed adaptive fusion and confidence-based abstention
- Integrated Llama 3.1 through Ollama
- Built the evaluation framework and Streamlit application
- Conducted validation, ablation studies, and held-out test evaluation

---

# Project Objective

Pathology Visual Question Answering requires reasoning over both:

- visual information from a pathology image
- semantic information from the accompanying question

Visual similarity alone can be misleading because visually similar pathology images may represent different organs, diseases, or findings.

The goal is to build a RAG system that:

- retrieves relevant pathology examples
- combines image and question relevance
- selects compact supporting evidence
- generates grounded answers
- estimates retrieval confidence
- abstains when evidence is unreliable

---

# Dataset: PathVQA

The project uses:

```text
flaviagiammarino/path-vqa
```

PathVQA contains pathology-related images with natural-language questions and answers, including histology slides, gross specimens, diagrams, and illustrations.

Final training index:

```text
2,599 training images
17,995 QA chunks
```

Each indexed image stores its image ID, path, description, QA pairs, and dataset split.

---

# System Architecture

The final architecture is:

```text
                          ┌───────────────────┐
                          │   Query Image     │
                          └─────────┬─────────┘
                                    │
                                    ▼
                             PLIP Image Encoder
                                    │
                                    ▼
                              Visual Scores
                                    │
                                    │
┌───────────────────┐               │
│     Question      │               │
└─────────┬─────────┘               │
          │                         │
          ▼                         │
   Question-Type Detector           │
          │                         │
    ┌─────┴─────┐                   │
    │           │                   │
 Yes/No       Open-ended            │
 α = 0.3       α = 0.8              │
    │           │                   │
    └─────┬─────┘                   │
          │                         │
          ▼                         │
    PLIP Text Encoder               │
          │                         │
          ▼                         │
 QA Semantic Similarity             │
          │                         │
          └─────────────┬───────────┘
                        ▼
                 Score-Level Fusion
                        │
                        ▼
               Top-1 Retrieved Image
                        │
                        ▼
                Top-2 QA Evidence
                        │
                        ▼
                    Llama 3.1
                        │
                        ▼
               Candidate RAG Answer
                        │
                        ▼
                 Confidence Gate
                        │
                 ┌──────┴──────┐
                 │             │
            Confidence      Confidence
             ≥ 0.396         < 0.396
                 │             │
                 ▼             ▼
              ANSWER        ABSTAIN
```

Final configuration:

```text
Yes/No α          = 0.3
Open-ended α      = 0.8
Top-K images      = 1
QA evidence       = 2
Candidate pool    = 30
Gate threshold    = 0.396
```

---

# PLIP Embeddings

The project uses:

```text
vinid/plip
```

PLIP produces **512-dimensional embeddings** for images and text.

```text
Image → PLIP Image Encoder → 512-D vector
Text  → PLIP Text Encoder  → 512-D vector
```

Vectors are L2-normalized, allowing cosine similarity to be computed as:

```python
similarity = database_vectors @ query_vector
```

---

# Custom NumPy VectorDB

A lightweight vector database was implemented directly using NumPy.

It supports:

- vector and metadata storage
- batch insertion
- exact cosine-similarity search
- save/load using pickle

Three indexes are used:

```text
db/image_db.pkl
db/text_db.pkl
db/qa_db.pkl
```

### Image DB
Stores image embeddings for visual retrieval.

### Text DB
Stores full-description embeddings used in earlier experiments.

### QA DB
Stores an independent embedding for every QA pair, enabling fine-grained semantic retrieval.

---

# Visual and Semantic Retrieval

For a query image:

```text
visual_score =
cosine(query_image, stored_image)
```

For a question:

```text
semantic_score =
cosine(question, stored_QA_chunk)
```

For each training image, the strongest associated QA match becomes its semantic relevance score.

This separates:

```text
How visually similar is the image?
```

from:

```text
How relevant is the stored evidence to the question?
```

---

# Adaptive Score-Level Fusion

Early experiments directly combined image and question embeddings, but this did not consistently improve retrieval because of the image/text modality gap.

The final system combines **scores instead of vectors**:

```text
combined_score =
α × normalized_visual_score
+
(1 - α) × normalized_semantic_score
```

The weight depends on question type:

```text
Yes/No:
α = 0.3
30% visual + 70% semantic

Open-ended:
α = 0.8
80% visual + 20% semantic
```

Question type is inferred only from the question text. Gold answers are never used for routing.

---

# QA-Level Evidence

Earlier versions embedded one long description per image. This introduced unrelated information and could exceed PLIP's text input length.

The final system indexes every QA pair independently.

After selecting the Top-1 image, the system retrieves its **two most semantically relevant QA chunks** and sends only those facts to the generator.

This reduces context noise while preserving query-specific evidence.

---

# RAG with Llama 3.1

Generation uses **Llama 3.1** through Ollama.

The LLM does not directly receive the image.

```text
Image
  ↓
PLIP Retrieval
  ↓
Relevant QA Evidence
  ↓
Llama 3.1
```

The model receives the question and retrieved QA evidence and is instructed to:

- answer using retrieved evidence
- return exactly `yes` or `no` for binary questions
- provide short open-ended answers
- return `unsure` when evidence is insufficient

A no-retrieval baseline is also included where Llama receives only the question.

---

# Confidence and Abstention

Visual similarity alone was unreliable because incorrect retrievals could still have similarity scores above `0.90`.

The final confidence mechanism uses:

```text
Visual similarity
Semantic similarity
Combined retrieval score
Top-1 / Top-2 ranking margin
```

Each score is converted into a percentile using **validation-set distributions only**.

### Yes/No Confidence

```text
confidence =
(
semantic_percentile
+ combined_percentile
+ margin_percentile
) / 3
```

### Open-Ended Confidence

```text
confidence =
(
visual_percentile
+ combined_percentile
+ margin_percentile
) / 3
```

Final decision:

```text
confidence >= 0.396 → ANSWER
confidence < 0.396  → ABSTAIN
```

The confidence value is a ranking signal, not a probability of correctness.

---

# Repository Structure

```text
pathology-rag/
├── app/
│   └── demo.py
├── data/
│   └── ...
├── db/
│   ├── image_db.pkl
│   ├── text_db.pkl
│   └── qa_db.pkl
├── results/
│   ├── final_test_summary.csv
│   ├── final_test_per_question.csv
│   └── v5_gate_per_question.csv
├── src/
│   ├── baseline.py
│   ├── build_descriptions.py
│   ├── build_index.py
│   ├── config.py
│   ├── embedder.py
│   ├── evaluate_final.py
│   ├── llm.py
│   ├── load_data.py
│   ├── rag.py
│   ├── retrieve_v5.py
│   └── vector_db.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd pathology-rag
```

Create and activate the environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install Llama 3.1 using Ollama:

```bash
ollama pull llama3.1
```

Start Ollama if required:

```bash
ollama serve
```

---

# Build the Project

Prepare PathVQA:

```bash
python src/load_data.py
```

Build description banks:

```bash
python src/build_descriptions.py
```

Build the vector indexes:

```bash
python src/build_index.py
```

Expected indexes:

```text
db/image_db.pkl
db/text_db.pkl
db/qa_db.pkl
```

---

# Run the Application

```bash
streamlit run app/demo.py
```

The application supports:

- random PathVQA examples
- custom image uploads
- adaptive fusion
- retrieved evidence visualization
- baseline comparison
- confidence scores
- answer/abstain decisions

---

# Evaluation Methodology

Architecture choices were tuned using the **validation split only**.

Experiments evaluated:

- image-only retrieval
- vector-level fusion
- description score fusion
- QA-level retrieval
- fusion weight α
- adaptive α
- Top-K
- number of evidence chunks
- confidence signals
- abstention threshold

After selecting the final configuration, all parameters were frozen before held-out testing.

Final test evaluation:

```text
100 questions
Random seed = 0
```

Metrics include:

- Exact Match
- Token F1
- Contains
- Yes/No Accuracy
- Open-Ended Exact Match
- Retrieval/Evidence Hit
- Coverage

---

# Validation Results

| System | F1 |
|---|---:|
| B0: LLM only | 0.091 |
| B1: Image-only RAG | 0.317 |
| V1: Vector-level fusion | 0.315 |
| V2: Description score fusion | 0.383 |
| V3b: QA-chunk fusion | 0.407 |
| V4: Adaptive fusion, K=3 | 0.464 |
| **V4: Adaptive fusion, K=1** | **0.507** |
| **V5: Gated, ~70% coverage** | **0.596** |

K experiment:

| K | F1 |
|---:|---:|
| **1** | **0.507** |
| 3 | 0.464 |
| 5 | 0.442 |

Increasing K improved retrieval coverage but introduced additional context noise.

---

# Final Held-Out Test Results

| System | Coverage | EM | F1 | Contains | Yes/No Acc. | Open-Ended EM |
|---|---:|---:|---:|---:|---:|---:|
| V4 Adaptive RAG | 1.00 | 0.300 | 0.324 | 0.320 | 0.386 | 0.232 |
| **V5 Confidence-Gated RAG** | **0.71** | **0.394** | **0.420** | **0.423** | **0.486** | **0.306** |

The confidence gate abstained on:

```text
29 / 100 questions
```

At 71% coverage:

```text
F1: 0.324 → 0.420
EM: 0.300 → 0.394
```

Gated results should always be interpreted together with coverage.

---

# What Worked

### QA-Level Retrieval
More precise and less noisy than embedding long image descriptions.

### Score-Level Fusion
Combining independent visual and semantic scores worked better than directly combining embeddings.

### Adaptive Fusion
Yes/No questions benefited from greater semantic weighting, while open-ended questions benefited from greater visual weighting.

### K = 1
A smaller retrieval context produced better final generation quality than K=3 or K=5.

### Multi-Signal Confidence
Using visual, semantic, combined, and margin information was more reliable than visual similarity alone.

### Abstention
The system could reject weak retrievals rather than confidently return unsupported answers.

---

# What Failed

### Image-Only Retrieval
High visual similarity did not guarantee semantic relevance.

### Vector-Level Fusion
Validation F1 was `0.315`, compared with `0.317` for image-only retrieval.

### Long Image Descriptions
They introduced unrelated facts and could be truncated by the PLIP text encoder.

### Visual-Only Gate
Incorrect candidates could still have visual similarity above `0.90`.

### Larger K
More retrieved evidence increased recall but also introduced noise and reduced answer quality.

---

# Limitations

- PathVQA contains heterogeneous image types such as histology, gross pathology, diagrams, and illustrations.
- PLIP image and text similarities have different score distributions.
- The final held-out evaluation contains only 100 questions.
- There is a validation/test generalization gap (`0.507` validation F1 vs. `0.324` ungated test F1).
- Question-type detection uses a simple rule-based approach.
- The NumPy VectorDB performs exact search and would not scale efficiently to millions of vectors.
- The LLM does not directly inspect the query image and depends on successful retrieval.
- The confidence score is not a calibrated probability of correctness.

---

# Key Findings

```text
QA-level chunks > long descriptions

Score-level fusion > vector-level fusion

Adaptive α > one fixed α

K = 1 > larger retrieval contexts

Multi-signal confidence > visual-only confidence

Abstention improves reliability on answered queries
```

---

# Video Demo

The demo covers:

- project objective
- PathVQA dataset
- architecture
- PLIP embeddings
- custom VectorDB
- adaptive multimodal retrieval
- QA-level evidence
- Llama RAG
- confidence and abstention
- evaluation results
- successes, failures, and limitations
- Streamlit application

**Video Demo:**  
[Watch the project demo](https://youtu.be/dE6iRl17y6o)

---

# Quick Run

```bash
source .venv/bin/activate

python src/load_data.py
python src/build_descriptions.py
python src/build_index.py

ollama pull llama3.1

python src/evaluate_final.py

streamlit run app/demo.py
```
