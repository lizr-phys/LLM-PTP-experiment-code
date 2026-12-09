import itertools,json,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
checks=[]
for model,mode,hardware in itertools.product(["gpt2_small","llama2_7b"],["gpu_only","paise","ideal"],["baseline","half_bandwidth"]):
    command=[sys.executable,"scripts/run_m1.py","--model",model,"--mode",mode,
        "--hardware",f"configs/hardware/{hardware}.json","--input-length","3",
        "--output-length","1","--batch-size","1","--seed","7","--smoke","--plan-only"]
    proc=subprocess.run(command,cwd=root,capture_output=True,text=True,check=True)
    result=json.loads(proc.stdout)
    assert result["status"]=="plan_only" and result["estimate"]["final_cache_length"]==3
    assert result["estimate"]["per_token_qkv_calls"]==(12 if model=="gpt2_small" else 32)
    checks.append(dict(model=model,mode=mode,hardware=hardware,argv=command,exit_code=proc.returncode))
print("CLI_PLAN_RESULT",json.dumps(dict(passed=True,scope="argument/shape plans; no numerical or simulation result",checks=checks)))
