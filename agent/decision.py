import json
from typing import Dict, Any, List
from openai import OpenAI
from agent.exceptions import DecisionError
from agent.utils import parse_json_response


class DecisionModule:
    """决策模块：生成巡检策略"""
    
    def __init__(self, api_key: str, base_url: str, model: str,
                 think_system_prompt: str, reflect_system_prompt: str,
                 think_max_retries: int, reflect_max_retries: int):
        """
        初始化决策模块
        
        Args:
            api_key: API密钥
            base_url: API基础URL
            model: 使用的模型名称
            think_system_prompt: ReAct推理提示词
            reflect_system_prompt: 反思评估提示词
            think_max_retries: 推理响应格式错误时的最大重试次数
            reflect_max_retries: 反思响应格式错误时的最大重试次数
        """
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.think_system_prompt = think_system_prompt
        self.reflect_system_prompt = reflect_system_prompt
        self.think_max_retries = think_max_retries
        self.reflect_max_retries = reflect_max_retries
    
    def think(self, perception_data: Dict[str, Any], 
              observation_history: List[Dict[str, Any]],
              reflection_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        ReAct推理：基于当前状态和历史推理下一步行动
        
        Args:
            perception_data: 感知数据
            observation_history: 已有的观察历史
            reflection_history: 反思历史记录
            
        Returns:
            包含thought和action的字典
        """      
        obs_text = ""
        if observation_history:
            obs_items = []
            for obs in observation_history[-3:]:
                tool = obs.get('tool', '')
                result_summary = obs.get('result_summary', '')
                params = obs.get('params', {})
                context_info = ""
                if tool == 'analyze_image' and params.get('camera_id'):
                    context_info = f" [摄像头{params['camera_id']}]"
                obs_items.append(f"- 执行{tool}{context_info}: {result_summary}")
            obs_text = "\n".join(obs_items)
        
        ref_text = ""
        if reflection_history:
            ref_items = []
            for ref in reflection_history[-3:]:
                conclusion = ref.get('conclusion', '')
                insight = ref.get('insight', '')
                if insight:
                    ref_items.append(f"- {conclusion} (经验: {insight})")
                else:
                    ref_items.append(f"- {conclusion}")
            ref_text = "\n".join(ref_items)
        
        user_prompt = f"""当前环境状态：
{json.dumps(perception_data, ensure_ascii=False, indent=2)}

已有观察历史：
{obs_text if obs_text else "暂无观察历史"}

反思历史：
{ref_text if ref_text else "暂无反思历史"}

请推理下一步行动。"""
        
        base_messages = [
            {"role": "system", "content": self.think_system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        last_raw_content = ""
        retry_prompt_text = ""

        for attempt in range(self.think_max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=base_messages if attempt == 0 else base_messages + [
                        {"role": "assistant", "content": last_raw_content},
                        {"role": "user", "content": retry_prompt_text}
                    ],
                    temperature=0.3
                )
                last_raw_content = response.choices[0].message.content
                return self._parse_think_response(last_raw_content)

            except DecisionError as e:
                print(f"⚠️ 推理响应格式错误 (尝试 {attempt + 1}/{self.think_max_retries})：{e}")

                if attempt < self.think_max_retries - 1:
                    retry_prompt_text = f"""你上一次的响应格式不正确，错误信息：{e}

请重新生成符合格式要求的响应。你必须输出合法的JSON格式：
{{
    "thought": "你的推理过程",
    "actions": [
        {{"tool": "工具名称", "params": {{"参数名": "参数值"}}}}
    ]
}}

请重新推理下一步行动。"""
                    print(f"🔄 触发重新思考...")
                else:
                    print(f"❌ 达到最大重试次数，使用默认策略")
                    return self._get_default_think(perception_data)
                    
            except Exception as e:
                print(f"❌ 推理失败：{e}")
                return self._get_default_think(perception_data)
    
    def reflect(self, action_result: Dict[str, Any], 
                action_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        反思评估：评估工具执行结果，决定是否需要调整
        
        Args:
            action_result: 工具执行结果
            action_info: 执行的动作信息（tool, params）
            
        Returns:
            反思结论字典
        """
        if action_info is None:
            action_info = {}
        
        tool_name = action_info.get('tool', '未知')
        params = action_info.get('params', {})
        
        result_text = json.dumps(action_result, ensure_ascii=False, indent=2) if isinstance(action_result, dict) else str(action_result)
        
        user_prompt = f"""执行的动作：{tool_name}
动作参数：{json.dumps(params, ensure_ascii=False)}
执行结果：
{result_text}

请评估执行结果。"""
        
        base_messages = [
            {"role": "system", "content": self.reflect_system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        last_raw_content = ""
        retry_prompt_text = ""

        for attempt in range(self.reflect_max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=base_messages if attempt == 0 else base_messages + [
                        {"role": "assistant", "content": last_raw_content},
                        {"role": "user", "content": retry_prompt_text}
                    ],
                    temperature=0.2
                )
                last_raw_content = response.choices[0].message.content
                return self._parse_reflect_response(last_raw_content)

            except DecisionError as e:
                print(f"⚠️ 反思响应格式错误 (尝试 {attempt + 1}/{self.reflect_max_retries})：{e}")

                if attempt < self.reflect_max_retries - 1:
                    retry_prompt_text = f"""你上一次的响应格式不正确，错误信息：{e}

请重新生成符合格式要求的响应。你必须输出合法的JSON格式：
{{
    "success": true或false,
    "conclusion": "你的评估结论",
    "needs_retry": true或false,
    "suggested_action": {{"tool": "工具名称", "params": {{}}}} 或 null,
    "insight": "经验总结"
}}

请重新评估执行结果。"""
                    print(f"🔄 触发重新反思...")
                else:
                    print(f"❌ 达到最大重试次数，使用默认反思结果")
                    return self._get_default_reflect(action_result)
                    
            except Exception as e:
                print(f"❌ 反思失败：{e}")
                return self._get_default_reflect(action_result)
    
    def _parse_think_response(self, content: str) -> Dict[str, Any]:
        parsed = parse_json_response(content)
        if parsed is None:
            raise DecisionError("推理响应JSON解析失败", level="MEDIUM")
        if 'thought' not in parsed:
            raise DecisionError("推理响应缺少thought字段", level="MEDIUM")
        if 'actions' in parsed:
            if isinstance(parsed['actions'], list):
                return parsed
        raise DecisionError("推理响应格式不正确", level="MEDIUM")
    
    def _parse_reflect_response(self, content: str) -> Dict[str, Any]:
        parsed = parse_json_response(content)
        if parsed is None:
            raise DecisionError("反思响应JSON解析失败", level="MEDIUM")
        required_keys = ['success', 'conclusion', 'needs_retry']
        if all(k in parsed for k in required_keys):
            parsed.setdefault('suggested_action', None)
            parsed.setdefault('insight', '')
            return parsed
        raise DecisionError("反思响应格式不正确", level="MEDIUM")
    
    def _get_default_think(self, perception_data: Dict[str, Any]) -> Dict[str, Any]:
        cameras = perception_data.get('cameras', [])
        camera_ids = [cam['id'] for cam in cameras] if cameras else ['cam_1']
        target = camera_ids[0] if camera_ids else 'cam_1'
        
        return {
            'thought': '默认策略：检查第一个摄像头',
            'actions': [
                {'tool': 'analyze_image', 'params': {'camera_id': target}}
            ]
        }
    
    def _get_default_reflect(self, action_result: Dict[str, Any]) -> Dict[str, Any]:
        has_error = 'error' in action_result if isinstance(action_result, dict) else False
        return {
            'success': not has_error,
            'conclusion': '反思模块响应格式错误，使用默认评估',
            'needs_retry': has_error,
            'suggested_action': None,
            'insight': ''
        }
