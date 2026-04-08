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
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")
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
