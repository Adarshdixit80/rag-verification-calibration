import json
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"

def get_json(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

def post_json(path, body):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))

# Wait up to 30s for backend model load
for _ in range(30):
    try:
        health = get_json("/api/health")
        if health.get("status") == "ok":
            break
    except Exception:
        time.sleep(1)

status = get_json("/api/model/status")
info = get_json("/api/model/info")
print("=== HEALTH ===", json.dumps(health, indent=2))
print("=== MODEL STATUS ===", json.dumps({
    k: status.get(k) for k in [
        "available", "model_identifier", "checkpoint_source", "device",
        "training_seed", "model_memory_mb", "load_time_ms", "default_temperature",
        "local_checkpoint_detected", "message"
    ]
}, indent=2))

# 4 Required Test Cases
TEST_CASES = [
    {
        "id": "case_1_supported",
        "name": "Supported Summary (Chandrayaan-3)",
        "reference_label": "Supported",
        "evidence": "India launched Chandrayaan-3 on July 14, 2023. The spacecraft successfully landed on the Moon on August 23, 2023.",
        "summary": "Chandrayaan-3 successfully landed on the Moon on August 23, 2023.",
    },
    {
        "id": "case_2_incorrect_date",
        "name": "Incorrect Date (Chandrayaan-3 2021)",
        "reference_label": "Hallucinated",
        "evidence": "India launched Chandrayaan-3 on July 14, 2023. The spacecraft successfully landed on the Moon on August 23, 2023.",
        "summary": "Chandrayaan-3 landed on the Moon on August 23, 2021.",
    },
    {
        "id": "case_3_incorrect_number",
        "name": "Incorrect Numerical Information (Revenue)",
        "reference_label": "Hallucinated",
        "evidence": "The company reported annual revenue of 500 million dollars in 2024.",
        "summary": "The company reported annual revenue of 900 million dollars in 2024.",
    },
    {
        "id": "case_4_unrelated",
        "name": "Unrelated Evidence (Cricket vs Mars)",
        "reference_label": "Unsupported",
        "evidence": "The Indian cricket team won an international cricket match in Mumbai.",
        "summary": "Scientists discovered water on Mars.",
    },
]

case_results = []
print("\n=== 4 REQUIRED LIVE VERIFICATION TEST CASES ===")
for tc in TEST_CASES:
    res = post_json("/api/verify", {"evidence": tc["evidence"], "summary": tc["summary"]})
    case_results.append({**tc, "result": res})
    print(
        f"[{tc['id']}] Ref={tc['reference_label']:<12s} | Pred={str(res['predicted_label']):<12s} | "
        f"RawConf={res['raw_confidence']} | CalConf(T=1.6773)={res['calibrated_confidence']} | "
        f"Logits={res['logits']} | Tokens={res['token_count']} | Latency={res['inference_time_ms']}ms"
    )

# 10-condition perturbation test
PERT_EVIDENCE = (
    "India launched Chandrayaan-3 on July 14, 2023. "
    "The spacecraft successfully landed on the Moon on August 23, 2023. "
    "The mission was conducted by ISRO from Sriharikota. "
    "It demonstrated soft landing near the lunar south pole. "
    "The Pragyan rover explored the lunar surface for several days."
)
PERT_SUMMARY = "Chandrayaan-3 launched on July 14, 2023 and successfully landed near the lunar south pole on August 23, 2023."

t0 = time.perf_counter()
all_cond = post_json("/api/run-all-conditions", {"evidence": PERT_EVIDENCE, "summary": PERT_SUMMARY, "seed": 42})
total_10_ms = round((time.perf_counter() - t0) * 1000.0, 2)

print(f"\n=== 10-CONDITION LIVE PERTURBATION TEST (total wall time: {total_10_ms} ms) ===")
for c in all_cond["conditions"]:
    pr = c["prediction"]
    print(
        f"  {c['condition']:22s} | Mod={c['modified_percentage']:6.2f}% | "
        f"Pred={str(pr['predicted_label']):<12s} | Raw={pr['raw_confidence']} | "
        f"Cal={pr['calibrated_confidence']} | Flip={c['prediction_changed']} | "
        f"Latency={pr['inference_time_ms']}ms"
    )

# Save LIVE_TEST_RESULTS.json
out_path = Path("rag-verification-calibration/LIVE_TEST_RESULTS.json").resolve()
payload = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "health": health,
    "model_status": status,
    "test_cases": case_results,
    "ten_condition_test": {
        "evidence": PERT_EVIDENCE,
        "summary": PERT_SUMMARY,
        "seed": 42,
        "total_wall_time_ms": total_10_ms,
        "response": all_cond,
    },
}
out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"\nSaved: {out_path}")
