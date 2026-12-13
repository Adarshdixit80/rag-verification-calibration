import json
import time
import urllib.request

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
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))

for _ in range(45):
    try:
        h = get_json("/api/health")
        if h.get("status") == "ok":
            break
    except Exception:
        time.sleep(1)

cs = get_json("/api/consensus/status")
print("=== CONSENSUS STATUS ===")
print(f"live_consensus_available: {cs['live_consensus_available']} ({cs['loaded_checkpoint_count']}/3)")
for m in cs["models"]:
    print(f"  {m['folder']:18s} | seed={m['seed']:3s} | available={m['available']} | T={m['fitted_temperature']}")

print("\n=== LIVE 3-MODEL MAJORITY VOTE TEST ===")
t0 = time.perf_counter()
res = post_json("/api/consensus/verify", {
    "evidence": (
        "Blues legend B.B. King was hospitalized for dehydration caused by Type II diabetes. "
        "His daughter Claudette King told the Los Angeles Times that he is much better and resting comfortably at home. "
        "The legendary guitarist thanked fans for their well wishes."
    ),
    "summary": "B.B. King was hospitalized briefly for dehydration due to Type II diabetes and is now recovering well at home.",
})
wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
print(f"Final Decision : {res['final_predicted_label']} ({res['agreement_type']})")
print(f"Votes          : Supported={res['votes_supported']} | Hallucinated={res['votes_hallucinated']}")
print(f"Mean Raw Conf  : {res['mean_raw_confidence']}")
print(f"Total Latency  : {res['total_inference_time_ms']} ms (first-call incl. lazy load wall={wall_ms} ms)")
print(f"Review Rec     : {res['review_recommendation']}")
for r in res["individual_results"]:
    print(f"  {r['folder']:18s} | pred={r['predicted_label']:12s} | raw={r['raw_confidence']:.4f} | cal={r['calibrated_confidence']} | T={r['temperature_used']:.4f} | {r['inference_time_ms']}ms")

# Second call (warm — all 3 models already cached in RAM!)
res2 = post_json("/api/consensus/verify", {
    "evidence": "The Indian cricket team won an international cricket match in Mumbai.",
    "summary": "Scientists discovered water on Mars.",
})
print(f"\n=== WARM 3-MODEL CALL (Unrelated Cricket vs Mars) ===")
print(f"Final Decision : {res2['final_predicted_label']} ({res2['agreement_type']}) | Total Warm Latency: {res2['total_inference_time_ms']} ms")
for r in res2["individual_results"]:
    print(f"  {r['folder']:18s} | pred={r['predicted_label']:12s} | raw={r['raw_confidence']:.4f} | {r['inference_time_ms']}ms")
