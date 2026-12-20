# Support Routing Optimization: AI vs Human Agents

A reproducible project for allocating customer-support requests between an AI assistant, first-line operators (L1), and experts. Pipeline: dataset → supervised ML → Monte Carlo simulation → optimization → evaluation.

## Run

```bash
pip install -r requirements.txt
python run_project.py
```

The first run downloads the public Bitext dataset (26,872 question/answer pairs, 27 intents and 11 categories). The dataset is hybrid synthetic training data, not a real company's operational log.

## Methods

- TF-IDF + Logistic Regression predicts the high-level category (11 classes) and customer intent (27 classes) from the request text.
- SLSQP solves a constrained convex allocation model with direct costs, expected AI escalation costs, and quadratic congestion penalties.
- 500 Monte Carlo replications compare the optimizer with a transparent rule-based baseline.

## Model

Minimize `Σ(k,j) c[k,j]x[k,j] + Σ(j)q[j](Σ(k)x[k,j])²`, subject to `Σ(j)x[k,j]=d[k]`, `Σ(k)x[k,j]≤C[j]`, and `x[k,j]≥0`.

## Important limitations

The Bitext dataset does not record real AI-vs-human handling, AI success, escalations, queue wait times or agent capacities. AI-success probabilities, costs and channel capacities are transparent scenario assumptions in `config.py`, not learned facts. The waiting metric is a queue-load proxy, not measured customer wait time. The dataset is synthetic and model quality on it does not guarantee real-world performance. See `report.md`.

Dataset: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset (CDLA-Sharing-1.0).