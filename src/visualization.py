import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import yaml

# 导入自有模块
from src.grey_model import GreyGM11
from src.index_calculator import FiscalDisasterIndex

# 设置matplotlib中文，防止论文绘图乱码
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False

# 读取全局配置
def load_config() -> dict:
    config_path = Path(__file__).parent.parent / "configs" / "params.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg

def plot_grey_fit_pred(original_series, pred_series, save_path: Path):
    """
    绘制GM(1,1)原始序列、拟合与预测对比图
    """
    n_origin = len(original_series)
    x_origin = np.arange(1, n_origin + 1)
    x_all = np.arange(1, len(pred_series) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_origin, original_series, "o-", label="原始观测值", color="#2E86AB", linewidth=2)
    ax.plot(x_all, pred_series, "--", label="GM(1,1)拟合&预测", color="#A23B72", linewidth=2)
    ax.axvline(x=n_origin, linestyle=":", color="gray", label="样本边界")
    ax.set_xlabel("时序期数")
    ax.set_ylabel("灾害直接经济损失（亿元）")
    ax.set_title("GM(1,1)模型时序拟合与预测结果")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save_path.parent.mkdir(exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_fiscal_stress_compare(df: pd.DataFrame, save_path: Path):
    """
    绘制有无巨灾保险情景下财政压力对比曲线
    """
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, df["raw_fiscal_stress"], "o-", label="无保险情景", color="#F18F01", linewidth=2)
    ax.plot(x, df["smoothed_fiscal_stress"], "o-", label="引入巨灾指数保险情景", color="#C73E1D", linewidth=2)
    ax.fill_between(x, df["smoothed_fiscal_stress"], df["raw_fiscal_stress"], alpha=0.2, label="压力降低区间")
    ax.set_xlabel("时序期数")
    ax.set_ylabel("财政压力指数")
    ax.set_title("有无巨灾指数保险财政压力对比")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_residual_check(res_df: pd.DataFrame, save_path: Path):
    """
    绘制模型相对误差检验图
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(res_df.index, res_df["relative_error"], color="#592E83", alpha=0.7)
    ax.axhline(y=0.05, linestyle="--", color="red", label="5%误差阈值")
    ax.set_xlabel("时序编号")
    ax.set_ylabel("相对误差")
    ax.set_title("GM(1,1)拟合相对误差检验")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


if __name__ == "__main__":
    # 模拟测试数据，后续替换四川真实数据
    loss_data = np.array([28.2, 35.6, 41.3, 39.5, 48.7, 55.2, 62.1, 59.8])
    fiscal_data = np.array([125, 133, 141, 146, 154, 162, 171, 178])
    gdp_data = np.array([4200, 4560, 4930, 5210, 5670, 6120, 6590, 7010])

    # 模型运算
    gm = GreyGM11(loss_data)
    gm.fit()
    pred_all = gm.predict(steps=3)
    residual_df = gm.get_residual()

    calc = FiscalDisasterIndex(loss_data, fiscal_data, gdp_data)
    stress_df = calc.compare_smoothing_effect(coverage_ratio=0.3)

    # 输出图片目录
    out_dir = Path(__file__).parent.parent / "output"
    out_dir.mkdir(exist_ok=True)

    # 绘图并保存
    plot_grey_fit_pred(loss_data, pred_all, out_dir / "gm_fit_predict.png")
    plot_fiscal_stress_compare(stress_df, out_dir / "fiscal_stress_compare.png")
    plot_residual_check(residual_df, out_dir / "gm_relative_error.png")
    print("✅ 绘图完成，图片已保存至 output/ 文件夹！")
