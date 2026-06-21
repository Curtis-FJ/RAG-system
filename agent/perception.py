import time
import json
from typing import Dict, List, Any
from agent.utils import is_time_in_range as _is_time_in_range_util


class PerceptionModule:
    """感知模块：获取环境和系统状态"""
    
    def __init__(self, config):
        """
        初始化感知模块
        
        Args:
            config: Agent配置对象
        """
        self.config = config
    
    def get_current_time(self) -> Dict[str, Any]:
        """
        获取当前时间信息
        
        Returns:
            时间信息字典，包含 timestamp, hour, minute, is_night, time_period
        """
        now = time.localtime()
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", now),
            "hour": now.tm_hour,
            "minute": now.tm_min,
            "is_night": 23 <= now.tm_hour or now.tm_hour < 6,
            "time_period": self._get_time_period(now.tm_hour)
        }
    
    def get_camera_list(self) -> List[Dict[str, str]]:
        """
        获取摄像头列表
        
        Returns:
            摄像头列表，每个元素包含 id, name, path
        """
        return self.config.camera_list
    
    def get_active_rules(self, current_time: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        获取当前时间生效的规则
        
        Args:
            current_time: 当前时间信息
            
        Returns:
            当前生效的规则列表
        """
        hour = current_time.get('hour', 0)
        minute = current_time.get('minute', 0)
        
        try:
            with open(self.config.rules_json_path, 'r', encoding='utf-8') as f:
                rules = json.load(f)
            
            active_rules = []
            for rule in rules:
                time_range = rule.get('time_range', '00:00-24:00')
                if _is_time_in_range_util(hour, minute, time_range):
                    active_rules.append(rule)
            
            return active_rules
        except Exception as e:
            print(f"⚠️  获取规则失败: {e}")
            return []
    
    def _get_time_period(self, hour: int) -> str:
        """
        判断时间段
        
        Args:
            hour: 小时数
            
        Returns:
            时间段描述
        """
        if 6 <= hour < 12:
            return "上午"
        elif 12 <= hour < 18:
            return "下午"
        elif 18 <= hour < 23:
            return "晚间"
        else:
            return "深夜"
