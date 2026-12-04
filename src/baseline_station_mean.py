"""기준선 2: 대여소별 평소 패턴 (train의 대여소 x 요일 x 블록 평균 순유출).

사용법 (저장소 폴더에서):
    python src/baseline_station_mean.py --split val
    python src/baseline_station_mean.py --split test

- 예측값 = train 기간에 같은 대여소·같은 요일·같은 블록의 net_out 평균.
- train에 없던 대여소(또는 그 요일·블록 기록이 없는 경우)는 train 전체의 요일 x 블록 평균으로 채운다.
- 평균은 train으로만 계산한다. 모델들도 train으로만 학습하므로 같은 조건이다.
- 튜닝할 값이 없으므로 baseline_last_week처럼 val과 test를 모두 계산한다.
- 결과: results/metrics/baseline_station_mean_<val|test>.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from evaluate import DEFAULT_DATA, TARGET, evaluate

KEYS = ["station_id", "weekday", "block"]
FALLBACK = ["weekday", "block"]


def baseline_station_mean(target_df, train_df):
    """target_df 각 행에 train의 대여소 x 요일 x 블록 평균을 돌려준다. 없으면 요일 x 블록 평균."""
    t = target_df[KEYS].copy().reset_index(drop=True)
    t["station_id"] = t["station_id"].astype(str)
    tr = train_df[KEYS + [TARGET]].copy()
    tr["station_id"] = tr["station_id"].astype(str)
    fine = tr.groupby(KEYS)[TARGET].mean().rename("pred").reset_index()
    coarse = tr.groupby(FALLBACK)[TARGET].mean().rename("fallback").reset_index()
    t = t.merge(fine, on=KEYS, how="left").merge(coarse, on=FALLBACK, how="left")
    n_missing = int(t["pred"].isna().sum())
    if n_missing:
        print(f"[기준선] 대여소 평균이 없는 {n_missing}행({n_missing / len(t):.2%})은 요일 x 블록 평균으로 채움")
    return t["pred"].fillna(t["fallback"]).fillna(0).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA), help="train.csv, val.csv, test.csv가 있는 폴더")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()

    cols = ["station_id", "date", "weekday", "block", TARGET]
    read = lambda n: pd.read_csv(Path(a.data_dir) / f"{n}.csv", usecols=cols, dtype={"station_id": str})
    train, target = read("train"), read(a.split)
    evaluate(target, baseline_station_mean(target, train), model_name=f"baseline_station_mean_{a.split}")


if __name__ == "__main__":
    main()
