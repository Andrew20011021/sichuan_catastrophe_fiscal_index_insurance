import yaml
import numpy as np
import pandas as pd
from pathlib import Path

# 读取全局配置
def load_config() -> dict:
    config_path = Path(__file__).parent.parent / "configs" / "params.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg

from src.grey_model import GreyGM11

class FiscalDisasterIndex:
    """
    巨灾财政指数计算 & 财政平滑效应测算
    """
    def __init__(self, loss_series, fiscal_exp_series, gdp_series):
        self.loss = np.array(loss_series, dtype=np.float64)
        self.fiscal_exp = np.array(fiscal_exp_series, dtype=np.float64)
        self.gdp = np.array(gdp_series, dtype=np.float64)

    def calc_fiscal_stress_index(self):
        """构建财政压力指数：灾害损失 / 地方财政可用财力"""
        stress_index = self.loss / (self.fiscal_exp + 1e-8)
        return stress_index

    def simulate_insurance_smoothing(self, coverage_ratio: float):
        """
        模拟引入巨灾指数保险后的财政支出平滑
        :param coverage_ratio: 保险赔付覆盖灾害损失比例
        :return: 平滑后财政压力序列
        """
        insurance_payout = self.loss * coverage_ratio
        new_fiscal_burden = self.loss - insurance_payout
        new_stress = new_fiscal_burden / (self.fiscal_exp + 1e-8)
        return new_stress

    def compare_smoothing_effect(self, coverage_ratio: float):
        """对比有无保险情况下财政压力，输出评价指标"""
        raw_stress = self.calc_fiscal_stress_index()
        smoothed_stress = self.simulate_insurance_smoothing(coverage_ratio)
        result_df = pd.DataFrame({
            "raw_fiscal_stress": raw_stress,
            "smoothed_fiscal_stress": smoothed_stress,
            "stress_reduction": raw_stress - smoothed_stress
        })
        return result_df


if __name__ == "__main__":
    # 模拟四川时序测试数据
    loss_data = np.array([28.2, 35.6, 41.3, 39.5, 48.7, 55.2, 62.1, 59.8])
    fiscal_data = np.array([125, 133, 141, 146, 154, 162, 171, 178])
    gdp_data = np.array([4200, 4560, 4930, 5210, 5670, 6120, 6590, 7010])

    calc = FiscalDisasterIndex(loss_data, fiscal_data, gdp_data)
    res_df = calc.compare_smoothing_effect(coverage_ratio=0.3)
    print("财政压力平滑测算结果：")
    print(res_df)

    gm = GreyGM11(loss_data)
    gm.fit()
    pred_loss = gm.predict(steps=3)
    print("\n灾害损失GM(1,1)拟合+预测序列：")
    print(pred_loss)

    config = load_config()
    print("\n项目配置加载成功：")
    print(config)
