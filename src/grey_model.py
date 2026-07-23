import yaml
import numpy as np
import pandas as pd
from pathlib import Path

class GreyGM11:
    """
    GM(1,1)灰色预测模型
    适用于你的时序灾害损失、财政时序数据
    """
    def __init__(self, data_series: np.ndarray):
        # 原始序列 X^(0)
        self.x0 = np.array(data_series, dtype=np.float64)
        self.n = len(self.x0)
        self.x1 = None       # 一次累加序列 X^(1)
        self.z1 = None       # 紧邻均值生成序列
        self.a = None        # 发展系数
        self.b = None        # 灰作用量

    def _accumulate_1ago(self):
        """一次累加生成 AGO"""
        self.x1 = np.cumsum(self.x0)

    def _mean_adjacent(self):
        """紧邻均值生成"""
        z = []
        for i in range(1, self.n):
            z_val = 0.5 * self.x1[i] + 0.5 * self.x1[i-1]
            z.append(z_val)
        self.z1 = np.array(z)

    def fit(self):
        """模型参数辨识，最小二乘求解 a,b"""
        self._accumulate_1ago()
        self._mean_adjacent()
        # 构造矩阵 B, Y
        B = np.column_stack([-self.z1, np.ones_like(self.z1)])
        Y = self.x0[1:]
        # 最小二乘
        params = np.linalg.inv(B.T @ B) @ B.T @ Y
        self.a, self.b = params[0], params[1]
        return self.a, self.b

    def predict(self, steps: int):
        """
        预测
        :param steps: 向后预测期数
        :return: 原始序列 + 预测序列
        """
        if self.a is None or self.b is None:
            raise ValueError("请先执行 fit() 拟合模型")
        x1_fore = []
        # 初始值 x1(1) = x0(1)
        x1_1 = self.x1[0]
        for k in range(self.n + steps):
            term = (x1_1 - self.b / self.a) * np.exp(-self.a * k) + self.b / self.a
            x1_fore.append(term)
        # 累减还原得到 x0 预测
        x0_fore = []
        x0_fore.append(x1_fore[0])
        for i in range(1, len(x1_fore)):
            x0_fore.append(x1_fore[i] - x1_fore[i-1])
        return np.array(x0_fore)

    def get_residual(self):
        """计算拟合残差、相对误差（模型检验）"""
        full_pred = self.predict(steps=0)
        fit_vals = full_pred[:self.n]
        residual = self.x0 - fit_vals
        relative_error = np.abs(residual / (self.x0 + 1e-8))
        return pd.DataFrame({
            "original": self.x0,
            "fitted": fit_vals,
            "residual": residual,
            "relative_error": relative_error
        })


# 读取全局配置（复用路径方式，不再import configs）
def load_config() -> dict:
    config_path = Path(__file__).parent.parent / "configs" / "params.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


if __name__ == "__main__":
    # 测试示例
    # 模拟时序数据，后续替换为真实灾害损失序列
    test_data = np.array([12, 15, 18, 22, 26, 30, 35])
    model = GreyGM11(test_data)
    a, b = model.fit()
    print(f"发展系数 a = {a:.4f}, 灰作用量 b = {b:.4f}")
    pred_all = model.predict(steps=3)
    print("拟合+预测序列：", pred_all)
    err_df = model.get_residual()
    print(err_df)

    # 测试读取配置
    cfg = load_config()
    print("\n加载项目配置：", cfg)
