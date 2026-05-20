"""通过后端 API 测试 DeepSeek 翻译完整流程。"""
import json
import time

import httpx

TASK_PATH = (
    r"E:\研究数据\32\DVMM\DVMM-283 一般男女监控AV\xj镜便合作 "
    r"人妻在丈夫面前路上NTR 口套挑战后被寝取中出\DVMM-283_jp.srt"
)

print("Creating task with DeepSeek as primary...")
resp = httpx.post("http://127.0.0.1:18923/api/tasks", json={
    "file_path": TASK_PATH.replace("\x", "\\"),
    "source_lang": "ja",
    "translation_profile": "deepseek_flash",
    "fallback_chain": [],
}, timeout=10)
data = resp.json()
tid = data["task_id"]
print(f"Task: {tid[:8]} status={data['status']} stage={data['stage']}")

for i in range(30):
    time.sleep(3)
    resp2 = httpx.get(f"http://127.0.0.1:18923/api/tasks/{tid}", timeout=5)
    t = resp2.json()
    prog = t["progress"]
    print(f"  [{i:>2}] {t['status']}/{t['stage']} "
          f"overall={prog.get('overall_progress',0)}% "
          f"stage={prog.get('stage_progress',0)}% "
          f"segs={prog.get('total_segments',0)} "
          f"translated={prog.get('translated_count',0)}")
    if t["status"] in ("finished", "failed", "cancelled"):
        if t.get("error"):
            print(f"  ERROR: {t['error']}")
        if t.get("result"):
            print(f"  RESULT: {json.dumps(t['result'], ensure_ascii=False)[:300]}")
        break
else:
    print("  TIMEOUT: task did not complete in 90 seconds")
