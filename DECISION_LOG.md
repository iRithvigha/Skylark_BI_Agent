# Decision Log — Skylark BI Agent

This document captures key architectural and design decisions made during development.

---

## D1: LLM for Intent/Narrative Only, Not Math
**Date:** 2026-02-25  
**Decision:** The LLM (Groq llama-3.3-70b-versatile) is used **only** for intent parsing and narrative generation. All metric computation is deterministic Python in `analytics.py`.  
**Rationale:** LLMs hallucinate numbers. By restricting the LLM to structuring user input and narrating pre-computed results, we guarantee accurate metrics.  
**Tradeoff:** Limits flexibility — the LLM can't dynamically compute new metrics not coded in `analytics.py`.

---

## D2: Real Column IDs via API Discovery
**Date:** 2026-02-25  
**Decision:** Column IDs in `monday_client.py` are the **actual Monday.com internal IDs** (e.g., `color_mm0x41f8` for Deal Status), discovered by querying the boards' column schema via GraphQL.  
**Rationale:** Monday.com column IDs are opaque and board-specific. Initial guesses (`deal_status`, `status`, `text`) all failed. The only reliable approach is querying the API directly: `boards(ids: X) { columns { id title type } }`.  
**Impact:** If the board schema changes (columns added/renamed), the IDs in `monday_client.py` must be updated.

---

## D3: Dual-Board Architecture
**Date:** 2026-02-25  
**Decision:** Support two separate Monday.com boards — Deal Funnel (pipeline/sales) and Work Order Tracker (execution/billing) — with distinct column maps, cleaning, analytics, and rendering.  
**Rationale:** The two boards have fundamentally different data structures and business metrics. A single generic handler would be too lossy.  
**Tradeoff:** Adding a third board type requires new column map + analytics function + rendering logic.

---

## D4: 3-Layer Always-Answer Strategy
**Date:** 2026-02-25  
**Decision:** The chatbot never says "I don't understand." Three fallback layers ensure an answer:
1. **Structured analysis** — metrics + charts for pipeline/work order queries
2. **Full overview** — both boards' metrics when intent is vague
3. **Direct LLM Q&A** — pass raw data to Groq for free-form answers  

**Rationale:** User requirement: "I need answers no matter what." The intent parser now defaults to "overview" instead of "clarification."  
**Tradeoff:** Layer 3 (direct Q&A) may produce less accurate answers since the LLM reasons over a data sample, not full data.

---

## D5: API-First, CSV Fallback Data Loading
**Date:** 2026-02-25  
**Decision:** `data_loader.py` tries the live Monday.com API first. If that fails (no credentials, network error), it falls back to local CSV files.  
**Rationale:** Ensures the app always has data to work with, even offline or without API keys.  
**Tradeoff:** CSV data is stale — reflects a point-in-time export, not live board state.

---

## D6: Manual .env Loader (No python-dotenv)
**Date:** 2026-02-25  
**Decision:** Load `.env` file with a simple 5-line Python parser instead of the `python-dotenv` library.  
**Rationale:** `python-dotenv` had import issues in the virtual environment. A manual loader has zero dependencies and works identically for our use case (key=value lines).  
**Tradeoff:** Doesn't support python-dotenv features like variable interpolation or multiline values.

---

## D7: Pagination Limit of 500 Items
**Date:** 2026-02-25  
**Decision:** Fetch up to 500 items per board in a single API call (Monday.com's max per page).  
**Rationale:** Deal Funnel has ~346 items, Work Orders ~176. Both fit in one page at 500 limit.  
**Impact:** If a board grows beyond 500 items, cursor-based pagination must be implemented.

---

## D8: Amounts in INR (Rs.)
**Date:** 2026-02-25  
**Decision:** All monetary values are displayed as Rs. (Indian Rupees) with comma formatting.  
**Rationale:** Both boards contain masked Indian Rupee amounts. The business context is India-based.

---

## D9: Garbage Row Filtering
**Date:** 2026-02-25  
**Decision:** Filter out items where `name` matches known garbage values like "Deal name masked" (CSV header row imported as data item in Monday.com).  
**Rationale:** The Work Order board was imported from a CSV that had an empty first row, causing the header to be imported as a data row. The first item literally contains column titles as values.

---

## D10: Streamlit as UI Framework
**Date:** 2026-02-25  
**Decision:** Use Streamlit for the entire application — no separate backend/frontend.  
**Rationale:** Fastest path to a working BI chatbot. Streamlit handles auth UI, data display, charts, and deployment (Streamlit Cloud) in a single Python file.  
**Tradeoff:** Limited control over UI/UX compared to React/Next.js. No real-time updates — each query re-runs the full script.
