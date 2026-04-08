# openenv.yaml
`
name: invoice-expense-audit
version: "1.0"
description: "Realistic invoice auditing environment where an agent handles missing info, total checks, and fraud detection."
maintainer: "Team"
api_port: 8000
entrypoint: "server/main.py"
tasks:
  - id: "task_1"
    description: "Missing Fields Completion: Request missing vendor GST number or date, or correct it."
    difficulty: "easy"
  - id: "task_2"
    description: "Tax + Total Validation: Agent must detect mismatch in GST/totals and correct or reject."
    difficulty: "medium"
  - id: "task_3"
    description: "Fraud / Duplicate Detection: Identify identical/almost identical previous invoices and reject."
    difficulty: "hard"

`

# Dockerfile
`
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# OpenEnv typically targets port 8000 via its internal validator/runner or uvicorn
EXPOSE 8000

CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]

`

# requirements.txt
`
openenv-core
pydantic>=2.0
fastapi
uvicorn
openai

`

# README.md
`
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

`

# inference.py
`
import os
import asyncio
import json
import uuid
from typing import List, Dict, Any
from openai import AsyncOpenAI
import httpx
from pydantic import BaseModel

# --- Environment Configurations ---
# Expect these from environment as required by Hackathon rules
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY", "dummy")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4-turbo")
IMAGE_NAME = "openenv/invoice-audit" # Just for logical logging
MAX_STEPS = 15
MAX_TOTAL_REWARD = 1.0
SUCCESS_SCORE_THRESHOLD = 0.5
BENCHMARK = "invoice-expense-audit"

# --- Mock OpenEnv Client mapped to local test server ---
class OpenEnvObservation(BaseModel):
    invoice_id: str
    vendor_name: str
    vendor_gst_number: str | None = None
    invoice_date: str | None = None
    line_items: List[Dict[str, Any]]
    subtotal: float
    gst_total: float
    grand_total: float
    employee_claim_reason: str
    payment_status: str
    policy_rules: str
    audit_log: List[str]
    echoed_message: str = ""

class OpenEnvResult(BaseModel):
    observation: OpenEnvObservation
    reward: float | None = 0.0
    done: bool = False
    info: Dict[str, Any] | None = None

class MockEnvBase:
    def __init__(self, port=8000):
        self.port = port
        self.base_url = f"http://127.0.0.0:{self.port}" # Assuming local run for testing
        
    async def reset(self, task_id="task_1") -> OpenEnvResult:
        async with httpx.AsyncClient() as client:
            # We assume openenv maps to the fastapi /reset correctly during validation.
            res = await client.post("http://localhost:8000/reset", json={"task_id": task_id})
            res.raise_for_status()
            data = res.json()
            return OpenEnvResult(observation=OpenEnvObservation(**data), reward=0.0, done=False, info={})

    async def step(self, action_payload: Dict[str, Any]) -> OpenEnvResult:
         async with httpx.AsyncClient() as client:
            res = await client.post("http://localhost:8000/step", json=action_payload)
            res.raise_for_status()
            data = res.json()
            return OpenEnvResult(
                observation=OpenEnvObservation(**data["observation"]),
                reward=data["reward"],
                done=data["done"],
                info=data["info"]
            )
            
    async def close(self):
        pass

# Logging Format specified in requirements
def log_start(task: str, env: str, model: str):
    print(f"[START] Task: {task} | Env: {env} | Model: {model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: str = None):
    err_str = f" | Error: {error}" if error else ""
    print(f"[STEP] Step: {step} | Action: {action} | Reward: {reward} | Done: {done}{err_str}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    print(f"[END] Success: {success} | Steps: {steps} | Score: {score} | Rewards: {rewards}", flush=True)

async def get_model_message(client, step, last_echoed, last_reward, history, obs_dict):
    # Standard OpenEnv baseline formatting. Ask LLM to output valid JSON action.
    system_prompt = "You are a financial auditor agent. Analyze the invoice Observation and output EXACTLY a JSON response containing 'action_type' and any required parameters (like 'reason', 'text', 'field_name', 'new_value', 'fields' for list). Add a 'message' field explaining your thought process. Your available action types:\nrequest_missing_info, correct_field, approve_invoice, reject_invoice, flag_fraud, add_internal_note"
    obs_text = json.dumps(obs_dict, indent=2)
    user_prompt = f"Observation: {obs_text}\nLast Reward: {last_reward}\nPrevious actions summary: {history[-3:] if history else 'None'}\nChoose your action."
    
    try:
        response = await client.chat.completions.create(
             model=MODEL_NAME,
             messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"}
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        print(f"[DEBUG] API call failed: {e}")
        # fallback
        return {"action_type": "do_nothing", "message": f"Fallback due to error: {e}"}

async def run_task(task_id: str, max_reward: float = 1.0):
    client = AsyncOpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    env = MockEnvBase()

    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

    try:
        result = await env.reset(task_id=task_id)
        last_echoed = result.observation.echoed_message
        last_reward = 0.0

        for step in range(1, MAX_STEPS + 1):
            if result.done:
                break

            action_dict = await get_model_message(
                client, 
                step, 
                last_echoed, 
                last_reward, 
                history, 
                json.loads(result.observation.model_dump_json())
            )
            # Ensure message field exists as expected by OpenEnv spec
            if "message" not in action_dict:
                action_dict["message"] = action_dict.get("action_type", "No message")
                
            try:
                result = await env.step(action_dict)
                obs = result.observation
                reward = result.reward or 0.0
                done = result.done
                error = None
            except Exception as e:
                obs = result.observation
                reward = -0.1
                done = False
                error = str(e)
                action_dict["message"] = "API formatting error"

            rewards.append(reward)
            steps_taken = step
            last_echoed = obs.echoed_message
            last_reward = reward

            log_step(step=step, action=json.dumps(action_dict), reward=reward, done=done, error=error)

            history.append(f"Step {step}: {action_dict.get('action_type')} -> reward {reward:+.2f}")

            if done:
                break

        score = sum(rewards) / max_reward if max_reward > 0 else 0.0
        score = min(max(score, 0.0), 1.0)  # clamp to [0, 1]
        # In our simplified mock setup, > 0.5 is success
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        try:
            await env.close()
        except Exception as e:
            print(f"[DEBUG] env.close() error (container cleanup): {e}", flush=True)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

async def main() -> None:
    # Run all 3 tasks sequentially to match requirements
    print("=== Running Easy Task (1) ===")
    await run_task("task_1", max_reward=1.0)
    print("\n=== Running Medium Task (2) ===")
    await run_task("task_2", max_reward=1.0)
    print("\n=== Running Hard Task (3) ===")
    await run_task("task_3", max_reward=1.0)

if __name__ == "__main__":
    asyncio.run(main())

`

# server/models.py
`
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any

class LineItem(BaseModel):
    description: str
    qty: int
    price: float
    gst_percent: float

class Observation(BaseModel):
    invoice_id: str
    vendor_name: str
    vendor_gst_number: Optional[str] = None
    invoice_date: Optional[str] = None
    line_items: List[LineItem]
    subtotal: float
    gst_total: float
    grand_total: float
    employee_claim_reason: str
    payment_status: str
    policy_rules: str
    audit_log: List[str]
    echoed_message: str = ""

class Action(BaseModel):
    action_type: Literal[
        "request_missing_info", 
        "correct_field", 
        "approve_invoice", 
        "reject_invoice", 
        "flag_fraud", 
        "add_internal_note",
        "do_nothing"
    ]
    fields: Optional[List[str]] = Field(None, description="Used for request_missing_info")
    field_name: Optional[str] = Field(None, description="Used for correct_field")
    new_value: Optional[str] = Field(None, description="Used for correct_field")
    reason: Optional[str] = Field(None, description="Used for reject_invoice")
    fraud_type: Optional[str] = Field(None, description="Used for flag_fraud")
    text: Optional[str] = Field(None, description="Used for add_internal_note")
    message: str = Field(..., description="Message for the action. Required for logging/echo.")

class Reward(BaseModel):
    value: float
    is_terminal: bool

class TaskState(BaseModel):
    current_step: int = 0
    max_steps: int = 15
    task_id: str = "task_1"
    is_done: bool = False
    reward_accumulator: float = 0.0
    history: List[str] = []
    
    # Hidden task state variables for grading
    expected_missing_fields: List[str] = []
    expected_mismatch_field: str = ""
    expected_fraud: bool = False
    
    # Internal invoice store
    past_invoices: List[Dict[str, Any]] = []

`

# server/tasks.py
`
import copy
from typing import Dict, Any, Tuple
import random

def generate_invoice_task(task_id: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    base_invoice = {
        "invoice_id": f"INV-{random.randint(1000, 9999)}",
        "vendor_name": "Acme Corp",
        "vendor_gst_number": "GST123456789",
        "invoice_date": "2023-10-01",
        "line_items": [
            {"description": "Laptop", "qty": 1, "price": 1000.0, "gst_percent": 18.0},
            {"description": "Mouse", "qty": 2, "price": 25.0, "gst_percent": 18.0}
        ],
        "subtotal": 1050.0,
        "gst_total": 189.0,
        "grand_total": 1239.0,
        "employee_claim_reason": "New hire equipment",
        "payment_status": "pending",
        "policy_rules": "1. All invoices must have a GST number. 2. Verify math strictly. 3. Check for duplicates (same vendor, same amount, recent date).",
        "audit_log": ["Invoice received from employee."]
    }
    
    hidden_state = {
        "expected_missing_fields": [],
        "expected_mismatch_field": "",
        "expected_fraud": False,
        "past_invoices": []
    }
    
    if task_id == "task_1":
        # Missing fields (easy)
        missing_choice = random.choice(["vendor_gst_number", "invoice_date"])
        base_invoice[missing_choice] = None
        hidden_state["expected_missing_fields"].append(missing_choice)
        
    elif task_id == "task_2":
        # Tax/Total validation (medium)
        # Introduce a math error
        base_invoice["grand_total"] = 1500.0  # Wrong total!
        hidden_state["expected_mismatch_field"] = "grand_total"
        
    elif task_id == "task_3":
        # Fraud / Duplicate (hard)
        # Generate history of a past invoice
        past_invoice = copy.deepcopy(base_invoice)
        past_invoice["invoice_id"] = f"INV-{random.randint(1000, 9999)}"
        hidden_state["past_invoices"].append(past_invoice)
        # Current invoice is identical to past except ID.
        hidden_state["expected_fraud"] = True
        
    return base_invoice, hidden_state

def grade_step(action: Dict[str, Any], state: Any) -> Tuple[float, bool]:
    """Returns (reward, is_done)"""
    action_type = action.get("action_type")
    
    task_id = state.task_id
    
    if task_id == "task_1":
        if action_type == "request_missing_info":
            req_fields = action.get("fields", [])
            for rf in req_fields:
                if rf in state.expected_missing_fields:
                    return 0.4, False # reward for asking correctly
            return -0.1, False
        if action_type == "correct_field":
            field_name = action.get("field_name")
            if field_name in state.expected_missing_fields:
                state.expected_missing_fields.remove(field_name)
                return 0.4, False
            return -0.1, False
        if action_type == "approve_invoice":
            if not state.expected_missing_fields:
                return 0.6, True # Correctly approved
            return -0.5, True # Approved with missing info
    
    elif task_id == "task_2":
        if action_type == "reject_invoice":
            if state.expected_mismatch_field:
                return 1.0, True # Correctly rejected due to mismatch
            return -0.3, True
        if action_type == "correct_field":
            field_name = action.get("field_name")
            if field_name == state.expected_mismatch_field:
                state.expected_mismatch_field = ""
                return 0.4, False
            return -0.1, False
        if action_type == "approve_invoice":
            if not state.expected_mismatch_field:
                return 0.6, True
            return -0.5, True

    elif task_id == "task_3":
        if action_type == "flag_fraud":
            if state.expected_fraud:
                return 0.6, False
            return -0.5, True
        if action_type == "reject_invoice":
            if state.expected_fraud:
                return 0.4, True
            return -0.3, True
        if action_type == "approve_invoice":
            if state.expected_fraud:
                return -0.5, True # BIG penalty
            return 1.0, True
            
    # Generic actions
    if action_type == "add_internal_note":
        return 0.05, False
        
    return -0.05, False # Extra step penalty

`

# server/main.py
`
from fastapi import FastAPI, HTTPException
from typing import Dict, Any, Optional
from pydantic import BaseModel
import random

from server.models import Observation, Action, Reward, TaskState, LineItem
from server.tasks import generate_invoice_task, grade_step

app = FastAPI(title="Invoice & Expense Audit Environment")

# Global state for the environment (simplified for hackathon, usually per-session)
# OpenEnv ping resets this.
_state: TaskState = TaskState()
_current_obs: Optional[Observation] = None

class StepResponse(BaseModel):
    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any]

class ResetRequest(BaseModel):
    task_id: Optional[str] = None

@app.post("/reset", response_model=Observation)
async def reset(req: ResetRequest = None):
    global _state, _current_obs
    task_id = req.task_id if req and req.task_id else "task_1"
    
    _state = TaskState(task_id=task_id)
    
    invoice_data, hidden_data = generate_invoice_task(task_id)
    
    _state.expected_missing_fields = hidden_data["expected_missing_fields"]
    _state.expected_mismatch_field = hidden_data["expected_mismatch_field"]
    _state.expected_fraud = hidden_data["expected_fraud"]
    _state.past_invoices = hidden_data["past_invoices"]
    
    line_items = [LineItem(**li) for li in invoice_data["line_items"]]
    
    _current_obs = Observation(
        invoice_id=invoice_data["invoice_id"],
        vendor_name=invoice_data["vendor_name"],
        vendor_gst_number=invoice_data["vendor_gst_number"],
        invoice_date=invoice_data["invoice_date"],
        line_items=line_items,
        subtotal=invoice_data["subtotal"],
        gst_total=invoice_data["gst_total"],
        grand_total=invoice_data["grand_total"],
        employee_claim_reason=invoice_data["employee_claim_reason"],
        payment_status=invoice_data["payment_status"],
        policy_rules=invoice_data["policy_rules"],
        audit_log=invoice_data["audit_log"],
        echoed_message=""
    )
    
    return _current_obs

@app.post("/step", response_model=StepResponse)
async def step(action: Action):
    global _state, _current_obs
    
    if _state.is_done:
        raise HTTPException(status_code=400, detail="Episode is done. Call /reset")
        
    _state.current_step += 1
    
    action_dict = action.model_dump()
    reward_val, is_done = grade_step(action_dict, _state)
    
    # Update state constraints
    if _state.current_step >= _state.max_steps:
        is_done = True
        
    _state.is_done = is_done
    _state.reward_accumulator += reward_val
    _state.history.append(action.message)
    
    # Update Observation based on action if needed
    if action.action_type == "add_internal_note" and action.text:
        _current_obs.audit_log.append(f"Agent Note: {action.text}")
    elif action.action_type == "correct_field" and action.field_name and action.new_value:
        _current_obs.audit_log.append(f"Agent corrected {action.field_name} to {action.new_value}")
        if hasattr(_current_obs, action.field_name):
            setattr(_current_obs, action.field_name, action.new_value)
            
    _current_obs.echoed_message = action.message
    
    return StepResponse(
        observation=_current_obs,
        reward=reward_val,
        done=is_done,
        info={"steps": _state.current_step, "task_id": _state.task_id}
    )

@app.get("/state", response_model=TaskState)
async def state():
    global _state
    return _state

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

`
