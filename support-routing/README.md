# Support Routing Optimization: AI vs Human Agents

A reproducible project for allocating customer-support tickets between an AI assistant, first-line operators (L1), and experts. Pipeline: dataset → supervised ML → Monte Carlo simulation → optimization → evaluation.

## Run

```bash
pip install -r requirements.txt
python run_project.py
```

The first run downloads the public 8,469-row Customer Support Tickets CSV. The raw CSV is not committed because it contains customer names and email addresses; the loader drops direct identifiers immediately.

## Methods

- TF-IDF + Logistic Regression predicts ticket category from subject and description, with channel and product context.
- A second supervised classifier predicts ticket priority using text, category, channel and product.
- The selected dataset version has no observed time-to-resolution values, so regression is not trained.
- SLSQP solves a constrained convex allocation model with direct costs, expected AI escalation costs, and quadratic congestion penalties.
- 500 Monte Carlo replications compare the optimizer with a transparent rule-based baseline.

## Model

Minimize `Σ(k,j) c[k,j]x[k,j] + Σ(j)q[j](Σ(k)x[k,j])²`, subject to `Σ(j)x[k,j]=d[k]`, `Σ(k)x[k,j]≤C[j]`, and `x[k,j]≥0`.

## Important data limitations

The dataset does not record AI-vs-human handling, AI success, or explicit escalation. AI success probabilities, costs, and channel capacities are transparent scenario assumptions in `config.py`, not learned facts. The time-to-resolution field has no observed values in this source version. The waiting metric is a queue-load proxy, not measured customer wait time. See `report.md` for the full discussion.

Dataset sources: https://huggingface.co/datasets/anirudhhari/customer-support-tickets and https://www.kaggle.com/datasets/suraj520/customer-support-ticket-datasets