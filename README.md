# Invoice & Expense Audit Environment (OpenEnv Hackathon)

## Environment Description & Motivation
This is a realistic OpenEnv environment designed to simulate the day-to-day work of finance and accounting teams. Modern LLMs are frequently deployed for data extraction, but actual workflow automation requires logic reasoning such as checking totals, finding historical duplicate invoices (fraud), and actively rejecting/correcting issues.

This environment presents a comprehensive simulation for evaluating agent reasoning over tabular and historical metadata.

## Action & Observation Spaces
### Observation
- `invoice_id`, `vendor_name`, `vendor_gst_number`, `invoice_date`
- `line_items`: Array of item descriptions, quantity, price, and GST percent.
- `subtotal`, `gst_total`, `grand_total`
- `policy_rules`: Text describing instructions the agent must follow.
- `audit_log`: History of system and agent modifications.

### Action
- `request_missing_info(fields: list[str])`
- `correct_field(field_name, new_value)`
- `approve_invoice()`
- `reject_invoice(reason)`
- `flag_fraud(fraud_type)`
- `add_internal_note(text)`

## Tasks & Difficulty

| Task ID | Description | Difficulty |
|---------|-------------|------------|
| `task_1` | **Missing Fields Completion**: Invoice is missing standard fields. The agent must correct or request missing fields. | Easy |
| `task_2` | **Tax + Total Validation**: Invoice totals do not add up. The agent must catch the math discrepancy. | Medium |
| `task_3` | **Fraud / Duplicate**: Agent must scan `past_invoices` memory from history to identify an invoice that is identical except for ID. | Hard |

## Setup & Usage

### 1. Build and Run Server
```bash
docker build -t openenv/invoice-audit .
docker run -p 8000:8000 openenv/invoice-audit
```

*(Alternatively, run locally: `pip install -r requirements.txt` and `uvicorn server.main:app --host 0.0.0.0 --port 8000`)*

### 2. Run Baseline Evaluation
Ensure you have `OPENAI_API_KEY` (or `HF_TOKEN`) exported in your environment.
The baseline runs sequentially against tasks 1, 2, and 3.

```bash
export OPENAI_API_KEY="sk-..."
export MODEL_NAME="gpt-4-turbo"
python inference.py
```

### Baseline Scores
The baseline script logs exact `[START]`, `[STEP]`, and `[END]` traces as required by OpenEnv validation.
Average baseline score: `~0.8` (depends heavily on the LLM's adherence to JSON constraints).

---
*Environment passes `openenv validate` provided your infrastructure matches the hackathon template.*
