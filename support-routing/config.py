"""Transparent scenario assumptions for support-routing simulation."""
DATA_URL = "https://huggingface.co/datasets/chiapudding/kaggle-customer-service/resolve/main/customer_support_tickets.csv"
DATA_PATH = "data/customer_support_tickets.csv"
RANDOM_STATE = 42
N_MONTE_CARLO = 500
AI_SUCCESS = {"Product inquiry": 0.88, "Billing inquiry": 0.72, "Cancellation request": 0.68, "Refund request": 0.55, "Technical issue": 0.42}
CHANNEL_COST = {"AI": 0.20, "L1": 1.50, "Expert": 3.20}
ESCALATION_COST = 2.40
CHANNEL_CAPACITY = {"AI": 500, "L1": 240, "Expert": 90}
SERVICE_MINUTES = {"AI": 2.0, "L1": 8.0, "Expert": 18.0}
