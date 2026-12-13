import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
from app.services.consensus_service import get_historical_consensus_results
res = get_historical_consensus_results()
for r in res["conditions"]:
    print(
        f"{r['condition']:22s} | acc={r['consensus_accuracy']*100:5.2f}% | "
        f"f1={r['consensus_macro_f1']:.4f} | ece={r['consensus_ece']:.4f} | "
        f"unan={r['unanimous_count']}/582 | split={r['split_count']}/582"
    )
