# Monday.com NLP BI Chatbot

A minimal Streamlit chatbot that connects to Monday.com, fetches live board data, and generates pipeline/work-order intelligence using Groq (llama-3.3-70b-versatile).

## Architecture

```
app.py              Streamlit UI + orchestration (no business logic)
monday_client.py    Monday.com GraphQL client, dual-board DataFrame conversion, cleaning
analytics.py        Deterministic metrics: deal pipeline + work order analysis
llm.py              Groq intent parser + narrative generator
```

**Key rule:** The LLM never computes numbers. All math is in `analytics.py`.

## Supported Boards

| Board | Analysis | Key Metrics |
|---|---|---|
| **Deal Funnel** | Pipeline stages, deal values, sector/status breakdown | Total deals, total value, avg deal size |
| **Work Order Tracker** | Execution status, billing, collection tracking | Total orders, amount, billing %, collection % |

## Setup

```bash
cd monday
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Set environment variables (optional — can also enter in sidebar)
export MONDAY_API_KEY="your_monday_token"
export GROQ_API_KEY="your_groq_key"
export DEAL_BOARD_ID="your_deal_funnel_board_id"
export WO_BOARD_ID="your_work_order_board_id"

streamlit run app.py
```

## Streamlit Cloud Deployment

1. Push to GitHub.
2. Connect at [share.streamlit.io](https://share.streamlit.io).
3. Add secrets under **Settings > Secrets**:

```toml
MONDAY_API_KEY = "your_monday_token"
GROQ_API_KEY = "your_groq_key"
DEAL_BOARD_ID = "12345"
WO_BOARD_ID = "67890"
```

## Column Mapping

Monday.com uses internal column IDs that differ from display names. The `DEAL_FUNNEL_COLUMNS` and `WORK_ORDER_COLUMNS` dicts in `monday_client.py` map these IDs to standardized names.

To find your column IDs, run this GraphQL query in the [Monday API Explorer](https://monday.com/developers/v2/try-it-yourself):

```graphql
query {
  boards(ids: YOUR_BOARD_ID) {
    columns { id title type }
  }
}
```

Then update the maps in `monday_client.py` accordingly.

## Example Queries

- "How's our pipeline for mining this quarter?"
- "Show me won deals in renewables"
- "What's the work order status for railways?"
- "Give me a leadership update"
- "Show ongoing work orders"

## Decision Log

- **MVP focuses on pipeline + work order analysis.** Create/update operations not implemented.
- **Column IDs mapped via dicts** — requires one-time config per board.
- **Pagination capped at 50 items** — acceptable for MVP.
- **LLM temperature 0.1-0.2** for deterministic, repeatable output.
- **Amounts displayed in INR (Rs.)** matching the actual board data.
