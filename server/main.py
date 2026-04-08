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
