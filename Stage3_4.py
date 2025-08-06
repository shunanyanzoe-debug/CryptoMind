import pandas as pd, numpy as np, os, joblib, ast
from pathlib import Path
from collections import Counter
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error
from typing import Literal, Tuple
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
############改变小数
import matplotlib.ticker as mtick


def rolling_weekly_prediction(df: pd.DataFrame, save_dir: Path, roll_window: int = 52):
    model_configs = {
        "enet": {
            "estimator": ElasticNet(max_iter=10000, random_state=42),
            "param_grid": {
                "model__alpha": [0.01, 0.1, 1.0, 10.0],
                "model__l1_ratio": [0.1, 0.5, 0.9]
            }
        },
        "extra": {
            "estimator": ExtraTreesRegressor(random_state=42),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [5, 10],
                "model__max_features": ["sqrt", "log2"]
            }
        }
    }

    def get_feature_sets(df: pd.DataFrame):
        exclude_cols = ["date", "symbol", "return", "ret_lead1", "open", "high", "low", "close"]
        market_features = [col for col in df.columns if any(k in col for k in ["momentum", "volatility", "usd_volume", "base_volume", "return_sign", "excess_return", "strev"])]
        sentiment_features = [col for col in df.columns if any(k in col for k in ["weekly_compound"])]
        all_features = [col for col in df.columns if col not in exclude_cols]
        return {
            "all": all_features,
            "market": market_features,
            "sentiment": sentiment_features
        }

    # ✅ 修复点①：不要一开始就 dropna（否则会误删很多币的最后一周）
    df = df.copy()
    df["ret_lead1"] = df.groupby("symbol")["return"].shift(-1)
    # ❌ 原来的做法（我们删除了这句）：
    # df = df.dropna(subset=["ret_lead1"])
    weeks = sorted(df["date"].unique())
    feature_sets = get_feature_sets(df)

    for tag, feature_set in feature_sets.items():
        for model_key, config in model_configs.items():

            # ==== 全样本调参 ====
            # ✅ 只在调参用的数据中 dropna
            df_train_all = df.dropna(subset=["ret_lead1"])
            X_full = df_train_all[feature_set].copy()
            y_full = df_train_all["ret_lead1"].copy()
            imputer = SimpleImputer(strategy="mean")
            X_full_imputed = imputer.fit_transform(X_full)
            y_full_clean = y_full.fillna(0)

            pipe = Pipeline([
                ("scale", StandardScaler()),
                ("model", config["estimator"])
            ])
            grid = GridSearchCV(pipe, config["param_grid"], scoring="neg_mean_squared_error", cv=3, n_jobs=-1)
            grid.fit(X_full_imputed, y_full_clean)

            best_estimator = grid.best_estimator_
            best_param_dict = grid.best_params_

            model_save_dir = Path("models") / f"{model_key}_{tag}"
            model_save_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(best_estimator, model_save_dir / "final_model.pkl")
            with open(model_save_dir / "best_params.txt", "w") as f:
                f.write(str(best_param_dict))

            all_results, all_y_true, all_y_pred = [], [], []

            for i in range(roll_window, len(weeks) - 1):
                train_weeks = weeks[i - roll_window:i]
                test_week = weeks[i]

                # ✅ 修复点②：训练集 dropna（不能有空label），但测试集不 dropna（即使 y_true 是 NaN 也要保留）
                df_train = df[df["date"].isin(train_weeks)].dropna(subset=["ret_lead1"])
                df_test = df[df["date"] == test_week]

                X_test = df_test[feature_set].copy()
                y_test = df_test["ret_lead1"].copy()
                X_test_imputed = imputer.transform(X_test)
                y_pred = best_estimator.predict(X_test_imputed)

                result = df_test[["date", "symbol"]].copy()
                result["y_pred"] = y_pred
                result["y_true"] = y_test.values
                result["model_tag"] = f"{model_key}_{tag}"
                result["rank"] = result.groupby("date")["y_pred"].rank(ascending=False, method="first")
                all_results.append(result)

                all_y_true.extend(y_test.dropna().values)
                all_y_pred.extend([p for t, p in zip(y_test, y_pred) if not pd.isna(t)])

            r2 = r2_score(all_y_true, all_y_pred)
            mse = mean_squared_error(all_y_true, all_y_pred)
            print(f"R²: {r2:.4f} | MSE: {mse:.6f}")

            final_df = pd.concat(all_results, ignore_index=True)
            out_path = save_dir / f"pred_{model_key}_{tag}.csv"
            final_df.to_csv(out_path, index=False)
            print(f"save to: {out_path}")


def rolling_baseline_equal_weight(df_merged: pd.DataFrame, top_n: int = None) -> pd.DataFrame:
    df = df_merged.copy()

    # 构造 next week return（ret_lead1）
    df["ret_lead1"] = df.groupby("symbol")["return"].shift(-1)
    df.dropna(subset=["ret_lead1"], inplace=True)

    all_weeks = sorted(df["date"].unique())
    results = []

    for i in range(len(all_weeks) - 1):
        this_week = all_weeks[i]
        next_week = all_weeks[i + 1]

        df_this_week = df[df["date"] == this_week]
        df_next_week = df[df["date"] == next_week][["symbol", "ret_lead1"]]

        # 选取币种（等权持有）
        if top_n is not None:
            selected = df_this_week.sort_values("usd_volume", ascending=False).head(top_n)["symbol"]
        else:
            selected = df_this_week["symbol"]

        portfolio = pd.DataFrame({"symbol": selected})
        portfolio["weight"] = 1 / len(portfolio)

        merged = pd.merge(portfolio, df_next_week, on="symbol", how="left").dropna(subset=["ret_lead1"])
        merged["weighted_return"] = merged["weight"] * merged["ret_lead1"]
        ret = merged["weighted_return"].sum()

        results.append({"date": next_week, "baseline_return": ret})

    results_df = pd.DataFrame(results)
    results_df["cum_return"] = (1 + results_df["baseline_return"]).cumprod()

    # 计算指标
    mean_return = results_df["baseline_return"].mean()
    vol = results_df["baseline_return"].std()
    sharpe = mean_return / vol if vol != 0 else float("nan")

    print(f"\n Equal-Weight Baseline")
    print(f"Average Return: {mean_return:.4f}")
    print(f"Volatility:     {vol:.4f}")
    print(f"Sharpe Ratio:   {sharpe:.4f}")

    # ✅ 保存结果为 CSV，供主图调用
    results_df.to_csv("stage3-4_result/data/baseline_equal_weight.csv", index=False)

    # 可视化累计收益
    results_df["date"] = pd.to_datetime(results_df["date"])
    plt.figure(figsize=(10, 4))
    plt.plot(results_df["date"], results_df["cum_return"], label="Equal-Weight Baseline", linewidth=2)
    plt.title(f"Cumulative Return of Equal-Weight Baseline (top_n={top_n if top_n else 'ALL'})")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.legend()
    #plt.show()

    return results_df



####################################################
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Literal
import matplotlib.dates as mdates

def rolling_backtest_with_visuals_combined(
    pred_enet_df: pd.DataFrame,
    pred_extra_df: pd.DataFrame,
    strategy_tag: Literal["all", "market", "sentiment"],
    top_n: int,
    data_dir: Path,
    fig_dir: Path,
    pred_col: str = "y_pred"
):
    all_weeks = sorted(pred_enet_df["date"].unique())
    enet_ls_results, extra_ls_results = [], []
    enet_EW_results, extra_EW_results = [], []

    for i in range(len(all_weeks) - 1):
        this_week = all_weeks[i]
        next_week = all_weeks[i + 1]

        df_enet = pred_enet_df[pred_enet_df["date"] == this_week]
        df_extra = pred_extra_df[pred_extra_df["date"] == this_week]
        df_next = pred_enet_df[pred_enet_df["date"] == next_week][["symbol", "y_true"]]

        def compute_portfolio_return(df, long_syms, short_syms=None):
            if short_syms is None:
                portfolio = pd.DataFrame({"symbol": list(long_syms)})
                portfolio["weight"] = 1 / len(portfolio)
            else:
                long_df = pd.DataFrame({"symbol": list(long_syms)})
                short_df = pd.DataFrame({"symbol": list(short_syms)})
                long_df["weight"] = 1 / len(long_df)
                short_df["weight"] = -1 / len(short_df)
                portfolio = pd.concat([long_df, short_df], ignore_index=True)

            merged = pd.merge(portfolio, df_next, on="symbol", how="left").dropna()
            merged["weighted_return"] = merged["weight"] * merged["y_true"]
            return merged["weighted_return"].sum()

        # === 选币 ===
        enet_top = df_enet.sort_values(pred_col, ascending=False).head(top_n)["symbol"]
        enet_bot = df_enet.sort_values(pred_col, ascending=True).head(top_n)["symbol"]
        extra_top = df_extra.sort_values(pred_col, ascending=False).head(top_n)["symbol"]
        extra_bot = df_extra.sort_values(pred_col, ascending=True).head(top_n)["symbol"]

        # === enet ===
        enet_EW_ret = compute_portfolio_return(df_enet, enet_top)
        enet_ls_ret = compute_portfolio_return(df_enet, enet_top, enet_bot)
        enet_EW_results.append({"date": next_week, "return": enet_EW_ret})
        enet_ls_results.append({"date": next_week, "return": enet_ls_ret})

        # === extra ===
        extra_EW_ret = compute_portfolio_return(df_extra, extra_top)
        extra_ls_ret = compute_portfolio_return(df_extra, extra_top, extra_bot)
        extra_EW_results.append({"date": next_week, "return": extra_EW_ret})
        extra_ls_results.append({"date": next_week, "return": extra_ls_ret})

    # === 构建 DataFrame ===
    def build_df(results, label):
        df = pd.DataFrame(results)
        df["cum_return"] = (1 + df["return"]).cumprod()
        df["strategy"] = label
        return df

    df_enet_ls = build_df(enet_ls_results, "enet_ls")
    df_extra_ls = build_df(extra_ls_results, "extra_ls")
    df_enet_EW = build_df(enet_EW_results, "enet_EW")
    df_extra_EW = build_df(extra_EW_results, "extra_EW")

    # === 加入 baseline_EW 策略 ===
    baseline_df = pd.read_csv(data_dir / "baseline_equal_weight.csv")
    baseline_df["strategy"] = "baseline_EW"
    baseline_df["return"] = baseline_df["baseline_return"]
    baseline_df["date"] = pd.to_datetime(baseline_df["date"])
    baseline_df = baseline_df[["date", "return", "cum_return", "strategy"]]

    # === 合并所有策略结果 ===
    df_all = pd.concat([
        df_enet_ls, df_extra_ls, df_enet_EW, df_extra_EW, baseline_df
    ], ignore_index=True)

    df_all["date"] = pd.to_datetime(df_all["date"])
    df_all.to_csv(data_dir / f"rolling_backtest_{strategy_tag}.csv", index=False)

    # === 绘图 ===
    # === 绘制累计收益图（baseline_EW 为灰色） ===
    plt.figure(figsize=(12, 5))

    for strategy, group in df_all.groupby("strategy"):
        if strategy == "baseline_EW":
            plt.plot(group["date"], group["cum_return"], label=strategy, linewidth=2, color="gray")
        else:
            plt.plot(group["date"], group["cum_return"], label=strategy, linewidth=2)

    plt.title(f"Cumulative Return Comparison: {strategy_tag}")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.gca().yaxis.set_major_formatter(mtick.FormatStrFormatter('%.3f'))
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(fig_dir / f"cum_return_comparison_{strategy_tag}.png")
    plt.close()

    # === 输出柱状图（Sharpe, Volatility, Mean Return）===
    metrics = []
    for label, df in [
        ("enet_ls", df_enet_ls),
        ("extra_ls", df_extra_ls),
        ("enet_EW", df_enet_EW),
        ("extra_EW", df_extra_EW),
        ("baseline_EW", baseline_df)  # ✅ 加入 baseline_EW
    ]:
        ret = df["return"]
        metrics.append({
            "strategy": label,
            "sharpe": ret.mean() / ret.std() if ret.std() != 0 else float("nan"),
            "volatility": ret.std(),
            "mean_return": ret.mean()
        })

    metric_df = pd.DataFrame(metrics)
    metric_df.to_csv(data_dir / f"metrics_{strategy_tag}.csv", index=False)

    # === 绘制 3 张柱状图 ===
    for col in ["sharpe", "volatility", "mean_return"]:
        plt.figure(figsize=(8, 4))

        # ✅ 设置颜色：前4个默认色，最后一个 baseline_EW 用灰色
        colors = ["C0", "C1", "C2", "C3", "gray"]

        bars = plt.bar(metric_df["strategy"], metric_df[col], color=colors)
        plt.title(f"{col.title()} Comparison: {strategy_tag}")
        plt.ylabel(col.title())
        plt.grid(True, axis='y', linestyle='--', alpha=0.6)
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.3f}", ha="center", va="bottom", fontsize=10)
        plt.tight_layout()
        plt.savefig(fig_dir / f"{col}_bar_{strategy_tag}.png")
        plt.close()
