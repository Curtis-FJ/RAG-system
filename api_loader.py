import os
from dotenv import load_dotenv

load_dotenv()


def get_api_key() -> str:
    api_key = os.getenv("MODELSCOPE_API_KEY")
    if not api_key:
        raise ValueError("未找到 MODELSCOPE_API_KEY 环境变量，请在 .env 文件中配置")
    return api_key


def get_base_url() -> str:
    return os.getenv("MODELSCOPE_BASE_URL", "https://api-inference.modelscope.cn/v1/")
