import json
import os
import time
from typing import Optional, List, Dict, Any


def is_time_in_range(hour: int, minute: int, time_range: str) -> bool:
    try:
        parts = time_range.split("-")
        if len(parts) != 2:
            return False
        start_parts = parts[0].strip().split(":")
        end_parts = parts[1].strip().split(":")
        start_hour = int(start_parts[0])
        start_minute = int(start_parts[1]) if len(start_parts) > 1 else 0
        end_hour = int(end_parts[0])
        end_minute = int(end_parts[1]) if len(end_parts) > 1 else 0
        start_total = start_hour * 60 + start_minute
        end_total = end_hour * 60 + end_minute
        current_total = hour * 60 + minute
        if start_total <= end_total:
            return start_total <= current_total < end_total
        else:
            return current_total >= start_total or current_total < end_total
    except Exception:
        return False


def parse_json_response(raw_text: str) -> Optional[dict]:
    try:
        first_brace = raw_text.find("{")
        last_brace = raw_text.rfind("}")
        if first_brace == -1 or last_brace == -1 or first_brace > last_brace:
            return None
        json_str = raw_text[first_brace:last_brace + 1]
        return json.loads(json_str)
    except Exception:
        return None


def save_analysis_result(result: dict, image_path: str, output_dir: str) -> str:
    time_str = result.get("vlm_analysis", {}).get("time", "")
    if not time_str or " " not in time_str:
        time_str = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        date_part, time_part = time_str.split(" ", 1)
        year, month, day = date_part.split("-")
    except ValueError:
        date_part = time.strftime("%Y-%m-%d")
        time_part = time.strftime("%H:%M:%S")
        year, month, day = date_part.split("-")
    time_for_filename = time_part.replace(":", "-")

    date_dir = os.path.join(output_dir, year, month, day)
    os.makedirs(date_dir, exist_ok=True)

    image_name = os.path.splitext(os.path.basename(image_path))[0] or "image"

    parsed_result = result.get("qwen_analysis", {}).get("parsed_result", {})
    is_violation = parsed_result.get("is_violation", False)
    rule_id = parsed_result.get("rule_id", "")

    violation_str = str(is_violation)
    if rule_id and str(rule_id).strip():
        rule_id_clean = str(rule_id).replace(",", "_")
        violation_str += f"_{rule_id_clean}"

    filename = f"{image_name}_{time_for_filename}_{violation_str}.json"
    output_path = os.path.join(date_dir, filename)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    print(f"💾 分析结果已保存到：{output_path}")
    return output_path


def load_rules_from_json(json_file_path: str, format_type: str = "raw") -> List[dict]:
    """
    从JSON文件加载规则数据
    
    Args:
        json_file_path: JSON文件路径
        format_type: 格式类型
            - "raw": 返回原始数据格式
            - "monitor": 返回带metadata的格式（用于监控系统）
            - "querier": 返回带metadata的格式（用于查询系统）
            
    Returns:
        规则列表，格式取决于format_type参数
    """
    try:
        with open(json_file_path, "r", encoding="utf-8") as f:
            rules_data = json.load(f)

        if format_type in ("monitor", "querier"):
            formatted_rules = []
            for rule in rules_data:
                time_range = rule.get("time_range", "00:00-24:00")
                start_hour, end_hour, start_minute, end_minute = parse_time_range(time_range)
                formatted_rules.append({
                    "id": rule["id"],
                    "content": rule["content"],
                    "metadata": {
                        "location_tags": rule.get("location_tags", []),
                        "time_start": start_hour,
                        "time_end": end_hour,
                        "time_start_minute": start_minute,
                        "time_end_minute": end_minute,
                        "severity": rule.get("severity", "MEDIUM"),
                        "category": rule.get("category", "其他"),
                        "target_objects": rule.get("target_objects", [])
                    }
                })
            print(f"✅ 成功加载 {len(formatted_rules)} 条规则")
            return formatted_rules

        if format_type != "raw":
            print(f"⚠️ 未知的format_type值 '{format_type}'，使用raw格式返回")

        print(f"✅ 成功加载 {len(rules_data)} 条规则")
        return rules_data
    except Exception as e:
        print(f"❌ 加载规则文件失败: {e}")
        return []


def parse_time_range(time_range: str) -> tuple:
    try:
        start_str, end_str = time_range.split("-")
        start_parts = start_str.split(":")
        start_hour = int(start_parts[0])
        start_minute = int(start_parts[1]) if len(start_parts) > 1 else 0
        end_parts = end_str.split(":")
        end_hour = int(end_parts[0])
        end_minute = int(end_parts[1]) if len(end_parts) > 1 else 0
        return (start_hour, end_hour, start_minute, end_minute)
    except Exception:
        return (0, 24, 0, 0)
