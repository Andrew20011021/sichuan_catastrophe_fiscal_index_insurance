import yaml
import pandas as pd
from pathlib import Path

# 读取全局配置
def load_config() -> dict:
    config_path = Path(__file__).parent.parent / "configs" / "params.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg

def load_raw_data(file_name: str):
    """
    读取data/raw下原始数据
    :param file_name: 数据文件名
    :return: DataFrame
    """
    cfg = load_config()
    data_dir = Path(__file__).parent.parent / "data"
    file_path = data_dir / file_name
    df = pd.read_csv(file_path)
    return df

if __name__ == "__main__":
    # 测试读取配置
    config = load_config()
    print("项目配置加载成功：")
    print(config)
