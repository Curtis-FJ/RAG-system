from openai import OpenAI
import json
from agent.utils import parse_json_response


class VLMClient:
    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
    
    def analyze_surveillance_image(self, base64_image: str, system_prompt: str, user_prompt: str, stream: bool) -> dict:
        """
        分析监控图像，提取地点、时间信息并描述场景
        
        Args:
            base64_image (str): base64 编码的图像字符串
            system_prompt (str): 系统提示词
            user_prompt (str): 用户提示词
            stream (bool): 是否使用流式输出
            
        Returns:
            dict: 结构化分析结果，包含时间、地点、场景类型、描述等信息
        """
        response = self.client.chat.completions.create(
            model=self.model,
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
                            'text': user_prompt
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
            return self._parse_structured_result(result)
        else:
            raw_result = response.choices[0].message.content
            return self._parse_structured_result(raw_result)
    
    def _parse_structured_result(self, raw_text: str) -> dict:
        """
        解析 JSON 格式的结构化分析结果
        
        Args:
            raw_text (str): 原始文本结果
            
        Returns:
            dict: 解析后的结构化数据
        """
        # 默认返回值（所有字段默认为空字符串）
        result = {
            'time': '',
            'location': '',
            'scene_type': '',
            'description': '',
            'raw_text': raw_text
        }
        
        data = parse_json_response(raw_text)
        if data is not None:
            result['time'] = data.get('time', '') or ''
            result['location'] = data.get('location', '') or ''
            result['scene_type'] = data.get('scene_type', '') or ''
            result['description'] = data.get('description', '') or ''
            
            print(f"✅ JSON 解析成功")
            print(f"   时间：{result['time'] if result['time'] else '未识别'}")
            print(f"   地点：{result['location'] if result['location'] else '未识别'}")
            print(f"   场景：{result['scene_type'] if result['scene_type'] else '未识别'}")
            
            return result
        else:
            print(f"⚠️ JSON 解析失败：未找到有效的JSON格式")
            print(f"原始文本：{raw_text[:200]}...")
            result['raw_text'] = raw_text
            return result