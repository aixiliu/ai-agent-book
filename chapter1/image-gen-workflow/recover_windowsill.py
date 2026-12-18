#!/usr/bin/env python3
"""恢复 windowsill-plant 的生图任务（12-18 轮询 SSL 断，task 未失效）。

用法（需代理出公网，读 .env 的 key，不回显）：
    python recover_windowsill.py
"""
import json
import os

import requests
from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, ".env"))

KEY = os.getenv("DASHSCOPE_API_KEY", "")
TASK_ID = "361f94f2-253b-428f-8a4c-a12052067076"

r = requests.get(
    f"https://dashscope.aliyuncs.com/api/v1/tasks/{TASK_ID}",
    headers={"Authorization": f"Bearer {KEY}"},
    timeout=60,
)
j = r.json()
status = (j.get("output") or {}).get("task_status")
print("task_status:", status)
results = (j.get("output") or {}).get("results") or []

if results and status == "SUCCEEDED":
    url = results[0].get("url")
    img = requests.get(url, timeout=120)
    path = os.path.join(HERE, "outputs", "recovered_windowsill.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(img.content)
    print("✅ 恢复:", path, len(img.content), "bytes")
else:
    print("未能恢复:", json.dumps(j, ensure_ascii=False)[:300])
