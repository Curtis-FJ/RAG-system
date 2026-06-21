import time
from typing import Dict, Any, Optional


class AlertSender:
    """告警发送器"""
    
    LEVEL_ICONS = {
        "HIGH": "🔴",
        "MEDIUM": "🟠",
        "LOW": "🟡",
        "CRITICAL": "⛔"
    }
    
    def __init__(self, config):
        """
        初始化告警发送器
        
        Args:
            config: Agent配置对象
        """
        self.webhook = config.alert_webhook
        self.email = config.alert_email
    
    def send(
        self, 
        level: str, 
        message: str, 
        rule_ids: str,
        event_time: str
    ) -> Dict[str, Any]:
        """
        发送告警
        
        Args:
            level: 告警级别, HIGH/MEDIUM/LOW/CRITICAL
            message: 告警内容
            rule_ids: 触发规则ID列表，支持多规则ID用逗号分隔，为空字符串表示无关联规则
            event_time: 事件实际发生时间，格式 "YYYY-MM-DD HH:MM:SS"，可为空字符串
            
        Returns:
            发送结果字典
        """
        timestamp = event_time if event_time else time.strftime("%Y-%m-%d %H:%M:%S")
        
        alert_data = {
            "level": level,
            "message": message,
            "rule_ids": rule_ids if rule_ids else None,
            "timestamp": timestamp,
            "time_type": "event_time" if event_time else "processing_time"
        }
        
        self._print_alert(alert_data)
        
        if self.webhook:
            self._send_webhook(alert_data)
        
        if self.email:
            self._send_email(alert_data)
        
        return {"status": "sent", "data": alert_data}
    
    def _print_alert(self, alert_data: Dict[str, Any]) -> None:
        """
        打印告警信息
        
        Args:
            alert_data: 告警数据
        """
        icon = self.LEVEL_ICONS.get(alert_data['level'], "⚪")
        
        rule_ids = alert_data.get('rule_ids', '')
        
        print(f"{icon} [{alert_data['level']}] 告警通知")
        print(f"   内容: {alert_data['message']}")
        print(f"   规则: {rule_ids if rule_ids else '无'}")
        print(f"   时间: {alert_data['timestamp']}")
        print(f"   时间类型: {alert_data['time_type']}\n")
    
    def _send_webhook(self, alert_data: Dict[str, Any]) -> None:
        """
        发送Webhook通知
        
        Args:
            alert_data: 告警数据
        """
        pass
    
    def _send_email(self, alert_data: Dict[str, Any]) -> None:
        """
        发送邮件通知
        
        Args:
            alert_data: 告警数据
        """
        pass
