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
