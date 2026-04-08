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
