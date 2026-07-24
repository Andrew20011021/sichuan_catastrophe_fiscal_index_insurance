"""
项目主入口
运行方式：python main.py
基于GM(1,1)的四川省多灾巨灾财政指数保险财政平滑仿真测算
"""
import numpy as np
from src.grey_model import GreyGM11
from src.index_calculator import FiscalDisasterIndex
from src.visualization import plot_grey_fit_pred, plot_fiscal_stress_compare, plot_residual_check
from pathlib import Path

def main():
    # ============ 模拟时序数据，后续替换为四川真实csv数据 ============
    loss_data = np.array([28.2, 35.6, 41.3, 39.5, 48.7, 55.2, 62.1, 59.8])
    fiscal_data = np.array([125, 133, 141, 146, 154, 162, 171, 178])
    gdp_data = np.array([4200, 4560, 4930, 5210, 5670, 6120, 6590, 7010])

    print("===== 1. GM(1,1)灰色预测模型拟合 =====")
    gm = GreyGM11(loss_data)
    a, b = gm.fit()
    print(f"发展系数 a = {a:.4f}，灰作用量 b = {b:.4f}")
    pred_sequence = gm.predict(steps=3)
    residual_df = gm.get_residual()
    print("拟合残差与相对误差：")
    print(residual_df)

    print("\n===== 2. 财政压力指数 & 保险平滑效应测算 =====")
    calc = FiscalDisasterIndex(loss_data, fiscal_data, gdp_data)
    result_df = calc.compare_smoothing_effect(coverage_ratio=0.3)
    print(result_df)

    print("\n===== 3. 生成可视化图表 =====")
    output_dir = Path("./output")
    output_dir.mkdir(exist_ok=True)
    plot_grey_fit_pred(loss_data, pred_sequence, output_dir / "gm_fit_predict.png")
    plot_fiscal_stress_compare(result_df, output_dir / "fiscal_stress_compare.png")
    plot_residual_check(residual_df, output_dir / "gm_relative_error.png")
    print(f"✅ 全部图表已输出至 {output_dir.absolute()}")


if __name__ == "__main__":
    main()
