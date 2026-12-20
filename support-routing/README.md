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

## Latest run

GitHub Actions completed the tests and end-to-end experiment. Category classification reached 99.70% accuracy (Macro-F1 99.69%); intent classification reached 97.84% accuracy (Macro-F1 97.85%). Across 500 Monte Carlo runs, mean cost was 11,654.36 for optimization versus 31,553.02 for the rule baseline; waiting proxy was 15.25 versus 48.95. Escalation rate was higher under optimization (15.6% versus 8.7%), so this is a trade-off, not an improvement on every metric.

## Important limitations

Bitext is synthetic training data. It does not record real AI-vs-human handling, AI success, escalations, queue wait times or agent capacities. AI-success probabilities, costs and channel capacities are transparent scenario assumptions in `config.py`, not learned facts. The waiting metric is a queue-load proxy, not measured customer wait time. High ML scores on this dataset do not guarantee real-world performance. See `report.md`.

Dataset: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset (CDLA-Sharing-1.0).