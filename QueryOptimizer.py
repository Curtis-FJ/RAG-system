from openai import OpenAI
import json
from typing import Dict, Any
from agent.utils import parse_json_response


class QueryOptimizer:
    """查询优化器：使用大模型解析用户查询，提取关键信息"""
    
    def __init__(self, api_key: str, base_url: str):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
    
    def optimize_query(self, prompt: str, model: str, stream: bool, system_prompt: str) -> Dict[str, Any]:
        """
        使用大模型优化用户查询，提取关键信息
        
        Args:
            prompt: 用户查询语句
            model: 使用的模型名称
            stream: 是否使用流式输出
            system_prompt: 系统提示词
            
        Returns:
            dict: 包含优化后的查询信息
        """
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': prompt}
            ],
            stream=stream
        )
        
        if stream:
            raw_response = ""
            for chunk in response:
                if chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    raw_response += content
                    print(content, end='', flush=True)
        else:
            raw_response = response.choices[0].message.content
        
        result = parse_json_response(raw_response)
        if result is not None:
            return result
        else:
            raise ValueError("未找到有效的 JSON 格式")
