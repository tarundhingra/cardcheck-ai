# 💳 CardCheck AI

CardCheck AI is a simple Agentic AI application that helps users understand their credit-card transactions through natural-language questions.

Instead of manually checking every row in a statement, users can upload a CSV file and ask questions such as:

- Where did I spend the most money?
- Was I charged twice anywhere?
- What subscriptions am I currently paying for?
- Are there any unusually high transactions?
- Can you review my complete credit-card statement?

The application uses **Mistral AI** to understand the user’s request and **LangChain** to select the right financial analysis tool. All calculations are performed using **pandas**, which keeps the results transparent and reliable.

## 🚀 Live Demo

Try the deployed application here:

👉 **https://cardcheck-ai.streamlit.app/**

> Replace `PASTE_YOUR_STREAMLIT_APP_URL_HERE` with your deployed Streamlit URL, for example: `https://your-app-name.streamlit.app`

## ✨ What the Project Can Do

### Spending Summary

CardCheck AI can calculate:

- Total spending
- Average transaction amount
- Highest transaction
- Category-wise spending
- Merchant-wise spending

### Charge Review

The application can identify:

- Possible duplicate transactions
- Unusually high transactions
- Late fees, interest charges, and other financial fees

Duplicate and unusual transactions are shown as items that may require review. The application does not classify them as confirmed fraud.

### Subscription Detection

CardCheck AI can detect recurring payments from merchants such as:

- Netflix
- Spotify
- Amazon Prime
- YouTube Premium
- Canva
- Notion

It also estimates the monthly and annual cost of detected subscriptions.

### Natural-Language Questions

Users do not need to navigate through multiple dashboards. They can simply upload their statement and ask a question in normal language.

For example:

```text
Review my complete credit-card statement and tell me what needs my attention.
```

The agent can select multiple tools, review their results, and provide one combined response.

## 🧠 How It Works

```text
User uploads transaction CSV
            ↓
User asks a financial question
            ↓
Mistral AI understands the request
            ↓
LangChain selects the appropriate tool
            ↓
Pandas performs the financial calculation
            ↓
Mistral AI explains the verified result
            ↓
Answer is displayed in Streamlit
```

The language model does not directly calculate financial totals. It is mainly responsible for understanding the question, selecting tools, and explaining the structured outputs returned by Python functions.

## 🛠️ Tech Stack

- **Python** — application logic
- **Streamlit** — interactive web interface
- **LangChain** — agent and tool orchestration
- **Mistral AI** — natural-language understanding and tool selection
- **pandas** — transaction processing and calculations
- **python-dotenv** — local environment-variable management

## 📂 Project Structure

```text
cardcheck-ai/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── agent.py
│   ├── analytics.py
│   └── tools.py
│
└── sample_data/
    └── transactions.csv
```

## 📄 Required CSV Format

The uploaded CSV must contain these columns:

```csv
date,merchant,amount,category
2026-06-05,Swiggy,520,food
2026-06-10,Amazon,2499,shopping
2026-07-02,Netflix,649,entertainment
```

### Required columns

| Column | Description |
|---|---|
| `date` | Date of the transaction |
| `merchant` | Merchant or service name |
| `amount` | Transaction amount |
| `category` | Spending category |

## ⚙️ Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/cardcheck-ai.git
cd cardcheck-ai
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Mistral AI

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_api_key
MISTRAL_MODEL=mistral-small-latest
```

Never commit the `.env` file to GitHub.

### 5. Start the application

```bash
streamlit run app.py
```

## 💬 Questions to Try

```text
Where did I spend the most money?
```

```text
Was I charged twice anywhere?
```

```text
What subscriptions am I currently paying for?
```

```text
Are there any unusually high transactions?
```

```text
Review my complete credit-card statement.
```

## 🔐 Privacy and Safety

CardCheck AI is currently a portfolio and demonstration project.

Use only sample or anonymized transaction data. Do not upload:

- Full card numbers
- CVVs
- Account numbers
- Passwords or PINs
- Personal identification documents
- Real banking credentials

The application provides analysis and recommendations only. It does not make payments, contact banks, or modify financial accounts.

## ⚠️ Current Limitations

- Transactions must be uploaded manually as a CSV file.
- Subscription detection is based on merchant names and recurring patterns.
- Duplicate detection identifies possible duplicates, not confirmed fraudulent transactions.
- The project does not connect directly to banks or card providers.
- Conversation history is currently stored only for the active Streamlit session.

## 🔮 Possible Future Improvements

- Monthly spending comparison
- Category budget alerts
- Financial wellness score
- Persistent chat history using SQLite
- Downloadable statement-review reports
- Support for multiple cards
- PDF statement parsing
- Better recurring-payment detection

## 🎯 Why I Built This

I wanted to build an Agentic AI project that solves a practical financial problem while remaining transparent and easy to explain.

The main design decision was to separate the responsibilities clearly:

- **Mistral AI** understands the user’s request.
- **LangChain** manages tool selection and execution.
- **pandas** performs all financial calculations.
- **Streamlit** provides a simple interface for users.

This approach reduces hallucination because the language model does not calculate financial values directly.

## 👨‍💻 Author

**Tarun Dhingra**

- GitHub: `https://github.com/tarundhingra`
- LinkedIn: `www.linkedin.com/in/tarun-dhingra-19td`

---

If you find this project useful, consider giving the repository a ⭐.
