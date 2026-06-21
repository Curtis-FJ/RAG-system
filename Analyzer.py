from openai import OpenAI
import json
from agent.utils import parse_json_response

class QwenAnalyzer:
    """Qwen 模型分析器：用于分析违规情况"""
    
    def __init__(self, api_key: str, base_url: str):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
    
    def analyze_violation(self, prompt: str, model: str, stream: bool, system_prompt: str) -> dict:
        """
        使用Qwen模型分析违规情况（纯文本模式）
        
        Args:
            prompt: 分析提示词
            model: 使用的模型
            stream: 是否使用流式输出
            system_prompt: 系统提示词
            
        Returns:
            dict: 分析结果，包含原始响应和解析后的JSON
        """
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    'role': 'system',
                    'content': system_prompt
                },
                {
                    'role': 'user',
                    'content': prompt
                }
            ],
            stream=stream
        )
        
        if stream:
            result = ""
            for chunk in response:
                if chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    result += content
                    print(content, end='', flush=True)
            raw_response = result
        else:
            raw_response = response.choices[0].message.content
            print("📄 Qwen模型分析结果:")
            print("="*60)
            print(raw_response)
            print("="*60)
        
        parsed_result = parse_json_response(raw_response)
        if parsed_result is None:
            parsed_result = {
                "raw_response": raw_response,
                "parse_error": "未找到有效的JSON格式",
                "is_violation": None,
                "suggestion": "请检查模型输出格式"
            }
        
        return {
            "raw_response": raw_response,
            "parsed_result": parsed_result
        }
    
    def analyze_violation_with_image(self, prompt: str, model: str, stream: bool, system_prompt: str, base64_image: str) -> dict:
        """
        使用Qwen模型分析违规情况（多模态模式：图像+文本）
        
        Args:
            prompt: 分析提示词
            model: 使用的模型
            stream: 是否使用流式输出
            system_prompt: 系统提示词
            base64_image: base64 编码的图像字符串
            
        Returns:
            dict: 分析结果，包含原始响应和解析后的JSON
        """
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    'role': 'system',
                    'content': system_prompt
                },
                {
                    'role': 'user',
                    'content': [
                        {
                            'type': 'text',
                            'text': prompt
                        },
                        {
                            'type': 'image_url',
                            'image_url': {
                                'url': f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            stream=stream
        )
        
        if stream:
            result = ""
            for chunk in response:
                if chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    result += content
                    print(content, end='', flush=True)
            raw_response = result
        else:
            raw_response = response.choices[0].message.content
            print("📄 Qwen模型分析结果（多模态）:")
            print("="*60)
            print(raw_response)
            print("="*60)
        
        parsed_result = parse_json_response(raw_response)
        if parsed_result is None:
            parsed_result = {
                "raw_response": raw_response,
                "parse_error": "未找到有效的JSON格式",
                "is_violation": None,
                "suggestion": "请检查模型输出格式"
            }
        
        return {
            "raw_response": raw_response,
            "parsed_result": parsed_result
        }