"""Ridge 회귀로 대여소·블록별 순유출(net_out)을 예측한다.

다른 모델과 같은 조건
- 같은 train/val/test 분할, 같은 피처 11개(month 제외), 같은 evaluate()로 채점
- 설정(alpha)은 train으로 학습하고 val RMSE로 고른다. test는 --final에서 1회만 평가한다.
전처리: block, weekday는 원-핫, 숫자 피처는 train의 평균·표준편차로 표준화한다 (train으로만 맞춘다).

실행 예
    python src/models/train_ridge.py --tune --final     # alpha 비교 후 최종 평가
    python src/models/train_ridge.py --final --alpha 10  # alpha를 정해 두었다면 바로 최종 평가
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import DEFAULT_DATA, DEFAULT_OUT, evaluate

FEATURES = ["block", "weekday", "is_holiday", "temp_c", "rain_mm", "wind_ms",
            "lat", "lon", "docks", "net_prev_block", "net_prev_day"]
CATEGORICAL = ["block", "weekday"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
ALPHAS = [0.1, 1, 10, 100, 1000, 10000]      # 규제 강도 후보
SEED = 42


def load(directory, split, sample=None):
    df = pd.read_csv(directory / f"{split}.csv", usecols=FEATURES + ["station_id", "date", "net_out"],
                     dtype={c: "float32" for c in FEATURES})
    if sample and split == "train" and sample < len(df):
        df = df.sample(n=sample, random_state=SEED).sort_index()
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--tune", action="store_true", help="alpha를 val RMSE로 비교한다 (test는 보지 않음)")
    ap.add_argument("--final", action="store_true", help="선택한 alpha로 val과 test를 평가하고 저장한다 (test는 여기서 1회)")
    ap.add_argument("--alpha", type=float, default=None, help="alpha를 직접 지정. 없으면 튜닝표 1위를 쓴다")
    ap.add_argument("--sample", type=int, default=None, help="학습 행 수를 줄여 빠르게 시험한다")
    a = ap.parse_args()
    if not (a.tune or a.final):
        ap.error("--tune 또는 --final 중 하나는 지정해야 한다")

    train, val = load(a.data_dir, "train", a.sample), load(a.data_dir, "val")
    # 변환기는 train으로만 맞춘다 (val/test 정보가 섞이지 않게)
    tf = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC)]).fit(train[FEATURES])
    X = lambda d: tf.transform(d[FEATURES]).astype(np.float32)
    Xtr, ytr, Xva = X(train), train["net_out"].to_numpy(), X(val)
    tuning_path = DEFAULT_OUT / "Ridge_tuning_val.csv"

    if a.tune:
        rows = []
        for alpha in ALPHAS:
            t0 = time.time()
            model = Ridge(alpha=alpha, random_state=SEED).fit(Xtr, ytr)
            scores = evaluate(val, model.predict(Xva), "Ridge_tuning_val", save=False)
            rows.append(dict(alpha=alpha, **scores, seconds=round(time.time() - t0, 1)))
        DEFAULT_OUT.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(rows).sort_values("RMSE")
        table.to_csv(tuning_path, index=False)
        print("\n튜닝표 (val RMSE 오름차순)\n", table[["alpha", "RMSE", "MAE", "R2", "seconds"]].to_string(index=False))

    if a.final:
        alpha = a.alpha if a.alpha is not None else (
            float(pd.read_csv(tuning_path).iloc[0]["alpha"]) if tuning_path.exists() else 10.0)
        print(f"최종 설정: alpha={alpha:g}")
        model = Ridge(alpha=alpha, random_state=SEED).fit(Xtr, ytr)
        test = load(a.data_dir, "test")                          # test는 여기서 처음 읽는다
        evaluate(val, model.predict(Xva), "Ridge_val")
        evaluate(test, model.predict(X(test)), "Ridge_test")


if __name__ == "__main__":
    main()
