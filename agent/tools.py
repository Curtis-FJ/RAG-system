import time
import os
import json
import traceback
from typing import Dict, List, Any, Optional
from agent.exceptions import ExecutionError
from agent.utils import save_analysis_result as _save_analysis_result_util



class ToolExecutor:
    """工具执行器：调用具体工具"""
    
    def __init__(
        self, 
        monitor, 
        querier, 
        alert_sender, 
        camera_list: List[Dict[str, str]],
        results_output_dir: str
    ):
        """
        初始化工具执行器
        
        Args:
            monitor: SecurityMonitor 实例
            querier: ViolationQuerier 实例
            alert_sender: AlertSender 实例
            camera_list: 摄像头列表
            results_output_dir: 分析结果输出目录
        """
        self.monitor = monitor
        self.querier = querier
        self.alert_sender = alert_sender
        self.camera_list = camera_list
        self.results_output_dir = results_output_dir
        self.camera_map = {cam['id']: cam['path'] for cam in camera_list}
        self.tools = {
            "analyze_image": self._analyze_image,
            "query_violations": self._query_violations,
            "send_alert": self._send_alert
        }
    
    def execute(self, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行工具调用
        
        Args:
            tool_name: 工具名称
            params: 工具参数
            
        Returns:
            执行结果
        """
        if tool_name not in self.tools:
            return {
                "error": True,
                "error_type": "unknown_tool",
                "error_message": f"未知工具: {tool_name}",
                "tool_name": tool_name,
                "params": params,
                "available_tools": list(self.tools.keys())
            }
        
        try:
            return self.tools[tool_name](**params)
        except TypeError as e:
            error_detail = {
                "error": True,
                "error_type": "parameter_error",
                "error_message": f"参数错误: {str(e)}",
                "tool_name": tool_name,
                "params": params,
                "traceback": traceback.format_exc(),
                "hint": "传入的参数与工具函数签名不匹配，请检查参数名称和类型"
            }
            print(f"⚠️  工具参数错误 [{tool_name}]: {e}")
            print(f"    传入参数: {params}")
            return error_detail
        except KeyError as e:
            error_detail = {
                "error": True,
                "error_type": "missing_key",
                "error_message": f"缺少必要参数或键: {str(e)}",
                "tool_name": tool_name,
                "params": params,
                "traceback": traceback.format_exc(),
                "hint": "参数中缺少必要的字段，请检查参数完整性"
            }
            print(f"⚠️  工具缺少键 [{tool_name}]: {e}")
            return error_detail
        except FileNotFoundError as e:
            error_detail = {
                "error": True,
                "error_type": "file_not_found",
                "error_message": f"文件不存在: {str(e)}",
                "tool_name": tool_name,
                "params": params,
                "traceback": traceback.format_exc(),
                "hint": "指定的文件或路径不存在，请检查路径是否正确"
            }
            print(f"⚠️  文件不存在 [{tool_name}]: {e}")
            return error_detail
        except Exception as e:
            error_detail = {
                "error": True,
                "error_type": type(e).__name__,
                "error_message": str(e),
                "tool_name": tool_name,
                "params": params,
                "traceback": traceback.format_exc(),
                "hint": "运行时错误，请根据错误类型判断是否需要调整参数"
            }
            print(f"⚠️  工具执行失败 [{tool_name}]: {e}")
            return error_detail
    
    def _analyze_image(self, camera_id: str) -> Dict[str, Any]:
        """
        分析图像
        
        Args:
            camera_id: 摄像头ID，如 "cam_1"
            
        Returns:
            分析结果字典，包含 vlm_analysis, yolo_detections, relevant_rules, qwen_analysis
        """
        image_path = self._get_camera_image(camera_id)
        if not image_path:
            raise ValueError(f"未找到摄像头: {camera_id}，可用摄像头: {list(self.camera_map.keys())}")
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"摄像头图片不存在: {image_path}")
        
        print(f"🔍 正在分析摄像头 {camera_id}: {image_path}")
        result = self.monitor.analyze_surveillance_image(image_path)
        
        if 'error' not in result:
            saved_path = _save_analysis_result_util(result=result, image_path=image_path, output_dir=self.results_output_dir)
            result['saved_path'] = saved_path
        
        return result
    
    def _query_violations(self, query_text: str, date: str, category: str) -> Dict[str, Any]:
        """
        查询违规记录或规则信息
        
        Args:
            query_text: 自然语言查询文本
            date: 日期过滤，格式YYYY-MM-DD，支持多日期用逗号分隔，为空字符串表示不限制日期
            category: 规则分类过滤，如'道路安全'、'消防安全'等，为空字符串表示不限制分类
            
        Returns:
            查询结果字典
        """
        query = query_text
        if date:
            query += f"，日期{date}"
        if category:
            query += f"，{category}相关"
        return self.querier.query_violations(query)
    
    def _send_alert(self, level: str, message: str, rule_ids: str, event_time: str) -> Dict[str, Any]:
        """
        发送告警
        
        Args:
            level: 告警级别，HIGH/MEDIUM/LOW/CRITICAL
            message: 告警内容
            rule_ids: 触发规则ID列表，支持多规则ID用逗号分隔，为空字符串表示无关联规则
            event_time: 事件实际发生时间，可为空字符串
            
        Returns:
            发送结果
        """
        return self.alert_sender.send(
            level=level,
            message=message,
            rule_ids=rule_ids,
            event_time=event_time
        )
    
    def _get_camera_image(self, camera_id: str) -> Optional[str]:
        """
        获取摄像头当前画面路径
        
        Args:
            camera_id: 摄像头ID
            
        Returns:
            图片路径，未找到返回None
        """
        return self.camera_map.get(camera_id)
