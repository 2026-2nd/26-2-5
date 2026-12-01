"""baseline_station_mean.py 검증용 테스트. 손으로 계산한 답과 비교한다.

실행 (저장소 폴더에서):
    python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from baseline_station_mean import baseline_station_mean  # noqa: E402


def test_station_mean_and_fallback():
    train = pd.DataFrame({
        "station_id": ["A", "A", "B", "B"],
        "weekday": [0, 0, 0, 1],
        "block": [1, 1, 1, 1],
        "net_out": [2, 4, 6, 10],
    })
    target = pd.DataFrame({
        "station_id": ["A", "B", "C", "A"],
        "weekday": [0, 1, 0, 1],
        "block": [1, 1, 1, 1],
        "net_out": [0, 0, 0, 0],
    })
    pred = baseline_station_mean(target, train)
    # A·월·1블록 = (2+4)/2, B·화·1블록 = 10,
    # C는 train에 없음 -> 월·1블록 전체 평균 (2+4+6)/3, A·화·1블록은 기록 없음 -> 화·1블록 평균 10
    assert np.allclose(pred, [3, 10, 4, 10])


def test_no_target_leak():
    """target의 net_out은 예측에 쓰이지 않는다."""
    train = pd.DataFrame({"station_id": ["A"], "weekday": [0], "block": [0], "net_out": [5]})
    t1 = pd.DataFrame({"station_id": ["A"], "weekday": [0], "block": [0], "net_out": [0]})
    t2 = t1.assign(net_out=100)
    assert np.allclose(baseline_station_mean(t1, train), baseline_station_mean(t2, train))


if __name__ == "__main__":
    test_station_mean_and_fallback()
    test_no_target_leak()
    print("모든 테스트 통과")
