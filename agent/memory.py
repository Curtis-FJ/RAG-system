import sqlite3
import json
import time
import datetime
import threading
from typing import Dict, List, Any, Optional
from agent.exceptions import AgentMemoryError


class MemoryModule:
    """记忆模块：存储历史和状态"""
    
    def __init__(self, db_path: str):
        """
        初始化记忆模块
        
        Args:
            db_path: 数据库文件路径
        """
        self.db_path = db_path
        self.short_term: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._init_db()
    
    def _init_db(self):
        """初始化数据库"""
        try:
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)

            with self._lock:
                self.conn.execute('''
                    CREATE TABLE IF NOT EXISTS patrol_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        processing_time TEXT NOT NULL,
                        event_time TEXT,
                        camera_id TEXT,
                        action TEXT,
                        result TEXT,
                        violation_detected INTEGER DEFAULT 0
                    )
                ''')
                self.conn.execute('''
                    CREATE TABLE IF NOT EXISTS context_state (
                        key TEXT PRIMARY KEY,
                        value TEXT,
                        updated_at TEXT
                    )
                ''')
                self.conn.execute('''
                    CREATE TABLE IF NOT EXISTS reflection_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        context TEXT,
                        thought TEXT,
                        conclusion TEXT,
                        action_taken TEXT
                    )
                ''')
                self.conn.execute('''
                    CREATE TABLE IF NOT EXISTS cycle_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        cycle_id TEXT NOT NULL,
                        start_time TEXT NOT NULL,
                        end_time TEXT,
                        status TEXT NOT NULL,
                        total_actions INTEGER DEFAULT 0,
                        violations_found INTEGER DEFAULT 0,
                        error TEXT
                    )
                ''')
                self.conn.commit()
            print(f"✅ 记忆模块数据库初始化完成：{self.db_path}")
        except Exception as e:
            print(f"❌ 记忆模块数据库初始化失败：{e}")
            raise AgentMemoryError(f"数据库初始化失败：{e}", level="CRITICAL")
    
    def save_patrol_record(self, record: Dict[str, Any]) -> None:
        """
        保存巡检记录
        
        Args:
            record: 巡检记录字典，包含 processing_time, event_time, camera_id, action, result, violation_detected
        """
        try:
            with self._lock:
                self.conn.execute('''
                    INSERT INTO patrol_history 
                    (processing_time, event_time, camera_id, action, result, violation_detected)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (
                    record['processing_time'],
                    record.get('event_time', ''),
                    record.get('camera_id', ''),
                    record.get('action', ''),
                    json.dumps(record.get('result', {}), ensure_ascii=False),
                    1 if record.get('violation_detected') else 0
                ))
                self.conn.commit()
        except Exception as e:
            print(f"⚠️ 保存巡检记录失败：{e}")
    
    def is_duplicate_record(self, camera_id: str, event_time: str, rule_id: str, is_violation: bool) -> bool:
        """
        检查是否存在重复记录
        
        Args:
            camera_id: 摄像头ID
            event_time: 事件时间
            rule_id: 规则ID（仅违规记录需要）
            is_violation: 是否为违规记录
            
        Returns:
            是否存在重复记录
        """
        if not camera_id:
            return False
        
        try:
            with self._lock:
                if is_violation:
                    cursor = self.conn.execute('''
                        SELECT result FROM patrol_history 
                        WHERE camera_id = ? 
                        AND event_time = ?
                        AND violation_detected = 1
                    ''', (camera_id, event_time))
                    
                    for row in cursor.fetchall():
                        result = json.loads(row[0]) if row[0] else {}
                        existing_rule_id = result.get('qwen_analysis', {}).get('parsed_result', {}).get('rule_id', '')
                        if existing_rule_id == rule_id:
                            return True
                    return False
                else:
                    cursor = self.conn.execute('''
                        SELECT COUNT(*) FROM patrol_history 
                        WHERE camera_id = ? 
                        AND event_time = ?
                    ''', (camera_id, event_time))
                    
                    count = cursor.fetchone()[0]
                    return count > 0
        except Exception as e:
            print(f"⚠️ 检查重复记录失败：{e}")
            return False
    
    def save_reflection(self, record: Dict[str, Any]) -> None:
        try:
            with self._lock:
                self.conn.execute('''
                    INSERT INTO reflection_history 
                    (timestamp, context, thought, conclusion, action_taken)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    record.get('timestamp', time.strftime("%Y-%m-%d %H:%M:%S")),
                    record.get('context', ''),
                    record.get('thought', ''),
                    record.get('conclusion', ''),
                    record.get('action_taken', '')
                ))
                self.conn.commit()
        except Exception as e:
            print(f"⚠️ 保存反思记录失败：{e}")
    
    def save_cycle_record(self, record: Dict[str, Any]) -> None:
        """
        保存周期记录
        
        Args:
            record: 周期记录字典，包含 cycle_id, start_time, end_time, status, total_actions, violations_found, error
        """
        try:
            with self._lock:
                self.conn.execute('''
                    INSERT INTO cycle_history 
                    (cycle_id, start_time, end_time, status, total_actions, violations_found, error)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    record.get('cycle_id', ''),
                    record.get('start_time', ''),
                    record.get('end_time', ''),
                    record.get('status', 'unknown'),
                    record.get('total_actions', 0),
                    record.get('violations_found', 0),
                    record.get('error', '')
                ))
                self.conn.commit()
        except Exception as e:
            print(f"⚠️ 保存周期记录失败：{e}")

    def get_recent_reflections(self, hours: int, limit: int) -> List[Dict[str, Any]]:
        try:
            cutoff = (datetime.datetime.now() - datetime.timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
            with self._lock:
                cursor = self.conn.execute('''
                    SELECT id, timestamp, context, thought, conclusion, action_taken
                    FROM reflection_history 
                    WHERE timestamp >= ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                ''', (cutoff, limit))
                
                reflections = []
                for row in cursor.fetchall():
                    reflections.append({
                        'id': row[0],
                        'timestamp': row[1],
                        'context': row[2],
                        'thought': row[3],
                        'conclusion': row[4],
                        'action_taken': row[5]
                    })
            return reflections
        except Exception as e:
            print(f"⚠️ 获取反思记录失败：{e}")
            return []
    
    def get_recent_patrols(self, hours: int) -> List[tuple]:
        """
        获取最近的巡检记录
        
        Args:
            hours: 查询最近N小时的记录
            
        Returns:
            巡检记录列表
        """
        try:
            cutoff = (datetime.datetime.now() - datetime.timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
            with self._lock:
                cursor = self.conn.execute('''
                    SELECT * FROM patrol_history 
                    WHERE processing_time >= ?
                    ORDER BY processing_time DESC
                ''', (cutoff,))
                return cursor.fetchall()
        except Exception as e:
            print(f"⚠️ 获取巡检记录失败：{e}")
            return []
    
    def get_patrol_stats(self, hours: int) -> Dict[str, Any]:
        """
        获取巡检统计信息
        
        Args:
            hours: 统计最近N小时的数据
            
        Returns:
            统计信息字典
        """
        try:
            cutoff = (datetime.datetime.now() - datetime.timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
            with self._lock:
                cursor = self.conn.execute('''
                    SELECT 
                        COUNT(*) as total_patrols,
                        SUM(violation_detected) as total_violations,
                        COUNT(DISTINCT camera_id) as cameras_checked
                    FROM patrol_history 
                    WHERE processing_time >= ?
                ''', (cutoff,))
                row = cursor.fetchone()
            
            return {
                'total_patrols': row[0] if row else 0,
                'total_violations': row[1] if row else 0,
                'cameras_checked': row[2] if row else 0,
                'time_range_hours': hours
            }
        except Exception as e:
            print(f"⚠️ 获取巡检统计失败：{e}")
            return {
                'total_patrols': 0,
                'total_violations': 0,
                'cameras_checked': 0,
                'time_range_hours': hours
            }
    
    def get_violation_summary(self, hours: int) -> List[Dict[str, Any]]:
        """
        获取违规汇总信息（基于事件时间）
        
        Args:
            hours: 统计最近N小时的数据
            
        Returns:
            违规汇总列表
        """
        try:
            cutoff = (datetime.datetime.now() - datetime.timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
            with self._lock:
                cursor = self.conn.execute('''
                    SELECT camera_id, result, processing_time, event_time
                    FROM patrol_history 
                    WHERE COALESCE(NULLIF(event_time, ''), processing_time) >= ?
                    AND violation_detected = 1
                    ORDER BY COALESCE(NULLIF(event_time, ''), processing_time) DESC
                    LIMIT 10
                ''', (cutoff,))
                
                violations = []
                for row in cursor.fetchall():
                    camera_id = row[0]
                    result = json.loads(row[1]) if row[1] else {}
                    qwen_result = result.get('qwen_analysis', {})
                    parsed = qwen_result.get('parsed_result', {})
                    
                    violations.append({
                        'camera_id': camera_id,
                        'processing_time': row[2],
                        'event_time': row[3],
                        'rule_id': parsed.get('rule_id', ''),
                        'violation_type': parsed.get('violation_type', ''),
                        'severity': parsed.get('severity', 'MEDIUM')
                    })
            
            return violations
        except Exception as e:
            print(f"⚠️ 获取违规汇总失败：{e}")
            return []
    
    def update_context(self, key: str, value: Any) -> None:
        """
        更新上下文状态
        
        Args:
            key: 状态键名
            value: 状态值
        """
        try:
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with self._lock:
                self.conn.execute('''
                    INSERT OR REPLACE INTO context_state (key, value, updated_at)
                    VALUES (?, ?, ?)
                ''', (key, json.dumps(value, ensure_ascii=False), now))
                self.conn.commit()
        except Exception as e:
            print(f"⚠️ 更新上下文状态失败：{e}")
    
    def get_context(self, key: str) -> Optional[Any]:
        """
        获取上下文状态
        
        Args:
            key: 状态键名
            
        Returns:
            状态值，不存在返回None
        """
        try:
            with self._lock:
                cursor = self.conn.execute(
                    'SELECT value FROM context_state WHERE key = ?', (key,)
                )
                row = cursor.fetchone()
            return json.loads(row[0]) if row else None
        except Exception as e:
            print(f"⚠️ 获取上下文状态失败：{e}")
            return None
    
    def set_short_term(self, key: str, value: Any) -> None:
        """
        设置短期记忆
        
        Args:
            key: 记忆键名
            value: 记忆值
        """
        self.short_term[key] = value
    
    def get_short_term(self, key: str) -> Optional[Any]:
        """
        获取短期记忆
        
        Args:
            key: 记忆键名
            
        Returns:
            记忆值，不存在返回None
        """
        return self.short_term.get(key)
    
    def close(self) -> None:
        """关闭数据库连接"""
        try:
            with self._lock:
                self.conn.close()
            print("✅ 记忆模块数据库连接已关闭")
        except Exception as e:
            print(f"⚠️ 关闭数据库连接失败：{e}")
