# Dataset

The project uses the public **Bitext Customer Support LLM Chatbot Training Dataset**:
- Dataset card: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
- CSV: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv
- Dataset specification: 26,872 question/answer pairs, 27 intents and 11 high-level categories.

This is a hybrid synthetic dataset, not a raw operational support log. It is suitable for supervised intent/category recognition, but it does not contain real AI routing outcomes, human handling costs, escalation labels, queue wait times or actual agent capacities. AI-success probabilities, costs and capacities in `config.py` are explicit scenario assumptions and must not be presented as measured company data. The raw CSV is downloaded at runtime and not committed.