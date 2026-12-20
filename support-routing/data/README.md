# Dataset

The project uses the public Customer Support Tickets dataset (8,469 rows; 17 columns):
- Dataset card: https://huggingface.co/datasets/anirudhhari/customer-support-tickets
- CSV mirror: https://huggingface.co/datasets/chiapudding/kaggle-customer-service/resolve/main/customer_support_tickets.csv
- Original Kaggle dataset: https://www.kaggle.com/datasets/suraj520/customer-support-ticket-datasets

The CSV is downloaded at first run and is not committed because it contains customer names and email addresses. The pipeline drops direct identifiers immediately. The source does not contain actual AI-vs-human handling, AI success labels, or explicit escalation labels. AI success probabilities, costs, and capacities are scenario assumptions, not learned estimates.