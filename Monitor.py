import json
import time
import os
import base64
import io
from typing import List, Dict, Any
from PIL import Image
from RAG import SecurityRuleRetriever
from VLM import VLMClient
from YOLO import YOLODetector
from Analyzer import QwenAnalyzer
from api_loader import get_api_key, get_base_url
from agent.utils import save_analysis_result as _save_analysis_result_util
from agent.utils import load_rules_from_json as _load_rules_from_json_util
from agent.utils import parse_time_range as _parse_time_range_util


class Config:
    """统一配置管理类"""
    
    def __init__(self):
        self.api_key = get_api_key()
        self.base_url = get_base_url()

        # 文件路径配置
        self.image_path = "picture/diandongche.jpg"
        self.save_path = "results"
        
        # VLM配置
        self.vlm_model = "Qwen/Qwen3.5-35B-A3B"
        self.stream_vlm = False
        self.resize_img = True
        self.vlm_system_prompt = '''你是一个安防监控信息提取助手。
【核心任务】
1. 优先提取画面中叠加的文字信息（OSD），如时间戳、摄像头名称。
2. 客观描述画面全局环境，不要主观判断违规。
3. 输出严格的 JSON 格式，不要包含 Markdown 标记。
'''
        self.vlm_user_prompt = '''请分析监控画面，提取以下信息并输出 JSON：
{
    "time": "画面 OSD 叠加的时间戳文字",
    "location": "画面 OSD 叠加的地点/摄像头名称文字",
    "scene_type": "用精简词语概括场景功能属性",
    "description": "描述与安防规则判定相关的视觉信息"
}

【重要约束】
1. time 和 location 字段：必须读取画面 OSD 文字，不要推测或猜测
2. time 字段：格式为 "YYYY-MM-DD HH:MM:SS"，如 "2022-09-29 15:59:59"
3. 如果 time 和 location 字段文字无法识别则返回空字符串""
4. scene_type 字段：用精简通用词语概括场景功能（如车道、出入口、室内区域等）
5. description 字段：客观事实描述，包含物体、地点、物体状态等基本要素即可，禁止主观判断违规
6. 确保输出是合法的 JSON 格式，键名必须与上述一致
7. 如果 OSD 文字无法识别，对应字段返回空字符串""
'''

        # ANALYSIS配置
        self.analysis_model = "Qwen/Qwen3.5-35B-A3B"
        self.stream_analysis = False
        self.qwen_system_prompt = '''你是一个严格的安防规则执行器，不是规则审核员。

【核心原则】
1. 规则由管理员制定，你必须无条件执行，不得质疑规则的合理性
2. 即使规则看起来与常识不符，也要按规则字面意思判断
3. 你的任务是匹配"场景事实"与"规则条件"，不是评估规则本身
4. 规则优先级高于常识，当规则与常识冲突时，以规则为准

【分析任务】
你将收到监控图片和相关安防规则，请严格按照以下流程进行分析：

【第一步：规则适用性检查】
对每条规则，检查以下条件是否同时满足：
1. 当前时间是否在规则时间范围内？
2. 当前地点是否在规则地点标签中？
3. 检测对象是否与规则关注对象匹配？

【第二步：违规判定】
如果某条规则的三个条件都满足，则检查：
- 规则禁止的行为/对象是否在场景中出现？
- 如果是 → 判定为违规
- 如果否 → 判定为不违规

【第三步：输出结果】
根据判定结果填写 JSON 字段

【重要约束】
⚠️ 禁止质疑规则合理性（如"十字路口本来就应该有车"）
⚠️ 禁止用常识覆盖规则（如"这不符合交通规范"）
⚠️ 规则由管理员制定，你只负责执行匹配
⚠️ 即使规则看起来不合理，也要按规则字面意思判断
⚠️ 必须根据实际图片内容进行综合分析，YOLO检测结果仅供参考

【输出格式】
必须输出且仅输出以下 JSON 格式（不要添加任何额外文本）：
{
    "is_violation": true 或 false,
    "rule_id": "违规的规则 ID，如无违规则为空字符串，多个规则 ID 则用','分隔",
    "violation_type": "违规类型简要描述，如无违规则为空字符串",
    "severity": "违规严重度，必须从触发的规则中提取（以规则中的严重度为准），值为 HIGH/MEDIUM/LOW/CRITICAL 之一，如无违规则为空字符串",
    "confidence": 0.0 到 1.0 之间的浮点数,
    "suggestion": "具体处理建议，如无违规则写'持续监控'",
    "analysis": "按以下结构撰写：
        1. 规则适用性：逐条说明每条规则的时间/地点/对象匹配情况
        2. 事实陈述：场景中实际观察到的情况
        3. 匹配结论：哪条规则被触发或未触发
        4. 最终判定：违规或不违规的理由"
}

【输出要求】
- 必须输出有效的 JSON 格式
- 不得在分析中添加"规则可能存在错误"等质疑性内容
- 只陈述事实匹配情况，不评价规则合理性'''

        # EMBEDDING配置
        self.embedding_model = "Qwen/Qwen3-Embedding-8B"
        self.embedding_cache_file = "database/embedding_cache.db"
        self.embedding_batch_size = 10
        self.max_retries = 3

        # YOLO配置
        self.yolo_model_path = "./weights/best.pt"
        self.show_yolo = False
        self.yolo_verbose = False
        self.yolo_export_format = "onnx"
        self.yolo_class_file = "class_file/classes_en_cn.txt"

        # RAG配置
        self.rules_json_path = "database/rules.json"
        self.rules_db_path = "database/security_rules_db"
        self.retrieve_n_results = 3
        self.rag_collection_name = "rules"
        self.rag_force_update = False
        
        
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'base_url': self.base_url,
            'vlm_model': self.vlm_model,
            'analysis_model': self.analysis_model,
            'embedding_model': self.embedding_model,
            'yolo_model_path': self.yolo_model_path,
            'image_path': self.image_path,
            'rules_json_path': self.rules_json_path,
            'rules_db_path': self.rules_db_path,
            'embedding_cache_file': self.embedding_cache_file,
            'show_yolo': self.show_yolo,
            'stream_vlm': self.stream_vlm,
            'resize_img': self.resize_img,
            'stream_analysis': self.stream_analysis,
            'embedding_batch_size': self.embedding_batch_size,
            'retrieve_n_results': self.retrieve_n_results,
            'vlm_system_prompt': self.vlm_system_prompt,
            'vlm_user_prompt': self.vlm_user_prompt,
            'yolo_verbose': self.yolo_verbose,
            'yolo_export_format': self.yolo_export_format,
            'rag_collection_name': self.rag_collection_name,
            'rag_force_update': self.rag_force_update,
            'qwen_system_prompt': self.qwen_system_prompt
        }


class SecurityMonitor:
    """安防监控系统：整合 VLM + YOLO + RAG 功能"""
    
    def __init__(self, config: Config, retriever: SecurityRuleRetriever = None):
        """
        初始化安防监控系统
        
        Args:
            config: 配置对象
            retriever: 外部传入的规则检索器（可选，用于共享实例避免重复初始化）
        """
        self.config = config
        
        # 初始化各个组件
        self.vlm_client = VLMClient(
            api_key=config.api_key, 
            base_url=config.base_url,
            model=config.vlm_model
        )
        
        self.yolo_detector = YOLODetector(model_path=config.yolo_model_path, class_path=config.yolo_class_file)
        
        if retriever is not None:
            self.retriever = retriever
            self._external_retriever = True
        else:
            self.retriever = SecurityRuleRetriever(
                api_key=config.api_key,
                base_url=config.base_url,
                db_path=config.rules_db_path,
                collection_name=config.rag_collection_name,
                embedding_model=config.embedding_model,
                embedding_batch_size=config.embedding_batch_size,
                embedding_cache_file=config.embedding_cache_file,
                max_retries=config.max_retries
            )
            self._external_retriever = False
        
        # 初始化 Qwen 分析器
        self.qwen_analyzer = QwenAnalyzer(
            api_key=config.api_key,
            base_url=config.base_url
        )
        
        # 加载规则数据并初始化规则库（仅当使用内部创建的 retriever 时才需要）
        if not self._external_retriever:
            rules = _load_rules_from_json_util(config.rules_json_path, format_type='monitor')
            self._initialize_rules_database(rules)
    
    def _initialize_rules_database(self, rules: List[dict]):
        """初始化规则数据库"""
        if rules:
            self.retriever.add_rules(rules)
            print(f"✅ 规则库初始化完成，共 {self.retriever.get_rule_count()} 条规则")
    
    def analyze_surveillance_image(self, image_path: str) -> dict:
        """
        综合分析监控图像：VLM + YOLO + RAG
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            综合分析结果
        """
        print("🚀 开始综合分析监控图像...")
        
        img = self._load_and_resize_image(image_path)
        base64_image = self._encode_image(img)
        
        # 1. 使用 VLM 分析图像
        print("📊 使用 VLM 分析图像...")
        vlm_result = self.vlm_client.analyze_surveillance_image(
            base64_image=base64_image, 
            system_prompt=self.config.vlm_system_prompt,
            user_prompt=self.config.vlm_user_prompt,
            stream=self.config.stream_vlm
        )
        
        # 2. 使用 YOLO 进行目标检测
        print("🔍 使用 YOLO 进行目标检测...")
        yolo_result = self.yolo_detector.detect_image(
            image_path, 
            show=self.config.show_yolo, 
            verbose=self.config.yolo_verbose
        )
        
        # 3. 从 VLM 结构化结果中提取信息
        location = vlm_result.get('location', '') or '未知地点'
        time_info = vlm_result.get('time', '') or '未知时间'
        description = vlm_result.get('description', '') or '未知描述'
        scene_type = vlm_result.get('scene_type', '') or '未知场景类型'  # 新增字段，可用于优化 RAG 检索
        
        # 4. 从 YOLO 结果中提取检测到的对象
        detected_objects = [detection['class_name'] for detection in yolo_result['detection_info']]
        
        # 5. 使用 RAG 检索相关规则
        print("📚 检索相关安防规则...")
        time_info_dict = self._extract_time_info(time_info)
        
        prompt, relevant_rules = self.on_event_detected(
            detected_objects=detected_objects,
            location=location,
            time_info=time_info_dict,
            description=description,
            scene_type=scene_type
        )
        
        print("🤖 调用Qwen模型进行违规分析（多模态模式）...")
        qwen_result = self.qwen_analyzer.analyze_violation_with_image(
            prompt=prompt, 
            model=self.config.analysis_model, 
            stream=self.config.stream_analysis,
            system_prompt=self.config.qwen_system_prompt,
            base64_image=base64_image
        )
        
        # 7. 返回综合分析结果
        return {
            "vlm_analysis": vlm_result,
            "yolo_detections": yolo_result['detection_info'],
            "relevant_rules": relevant_rules,
            "analysis_prompt": prompt,
            "qwen_analysis": qwen_result
        }
    
    def _load_and_resize_image(self, image_path: str) -> Image.Image:
        """
        加载并调整图像尺寸
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            Image.Image: PIL Image 对象
        """
        img = Image.open(image_path)
        
        if not self.config.resize_img:
            return img
        
        width, height = img.size
        max_size = 2048
        
        if width <= max_size and height <= max_size:
            return img
        
        scale = max_size / max(width, height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        return resized_img
    
    def _encode_image(self, image: Image.Image) -> str:
        """
        将 PIL Image 对象编码为 base64 字符串
        
        Args:
            image: PIL Image 对象
            
        Returns:
            str: base64 编码的图像字符串
        """
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    def _extract_time_info(self, time_str: str) -> time.struct_time:
        """
        从时间字符串中提取完整的时间信息（时、分、秒），使用 time 库的 struct_time 存储
        
        Args:
            time_str: 时间字符串，格式如 "2022-09-29 15:59:59" 或 "15:59:59"
            
        Returns:
            time.struct_time: 时间结构对象
        """
        if ' ' in time_str and len(time_str.split(' ')[0].split('-')) == 3:
            time_obj = time.strptime(time_str, "%Y-%m-%d %H:%M:%S")
            return time_obj
        elif ':' in time_str:
            today = time.strftime("%Y-%m-%d")
            time_obj = time.strptime(f"{today} {time_str}", "%Y-%m-%d %H:%M:%S")
            return time_obj
        else:
            raise ValueError(f"无法解析时间格式：{time_str}")
    
    def on_event_detected(self, detected_objects: List[str], location: str, time_info: time.struct_time, description: str, scene_type: str):
        """
        当检测到事件时调用
        
        Args:
            detected_objects: 检测到的对象列表
            location: 地点信息
            time_info: time.struct_time 时间结构对象
            description: 场景描述
            scene_type: 场景类型
            
        Returns:
            tuple: (prompt, relevant_rules)
        """
        query = f"{location}（场景类型为{scene_type}）发现{'、'.join(detected_objects)}"
        
        # 检索相关规则
        relevant_rules = self.retriever.retrieve(
            query_text=query,
            current_time=time_info,
            current_location=location,
            n_results=self.config.retrieve_n_results
        )
        
        rules_text = "\n".join([f"[{r['id']}] {r['content']} (严重度：{r.get('metadata', {}).get('severity', 'MEDIUM')})" for r in relevant_rules])
        
        time_str = f"{time_info.tm_hour:02d}:{time_info.tm_min:02d}:{time_info.tm_sec:02d}"
        
        prompt = f"""【场景信息】
时间：{time_str}
地点：{location}
场景类型：{scene_type}
场景描述：{description}

【YOLO检测结果】（仅供参考，请根据实际图片验证）
检测到的对象：{'、'.join(detected_objects) if detected_objects else '无'}

【相关安防规则】
{rules_text}

请根据上述信息和实际图片内容进行违规分析。"""
        
        return prompt, relevant_rules


def main():
    """主函数：演示完整的安防监控流程"""
    
    # 创建统一配置
    config = Config()
    
    # 打印配置信息
    print("🔧 系统配置信息：")
    print("="*60)
    config_dict = config.to_dict()
    for key, value in config_dict.items():
        print(f"{key}: {value}")
    print("="*60)
    
    # 创建监控系统实例
    monitor = SecurityMonitor(config)
    
    try:
        # 分析监控图像
        result = monitor.analyze_surveillance_image(
            config.image_path
        )

        # 保存分析结果
        _save_analysis_result_util(result=result, image_path=config.image_path, output_dir=config.save_path)
        
        # 输出分析结果
        print("\n" + "="*60)
        print("📋 综合分析结果")
        print("="*60)
        
        print(f"📍 地点：{result['vlm_analysis']['location']}")
        print(f"⏰ 时间：{result['vlm_analysis']['time']}")
        print(f"🔍 检测到的对象：{[obj['class_name'] for obj in result['yolo_detections']]}")
        print(f"📚 相关规则数量：{len(result['relevant_rules'])}")
        
        if result['relevant_rules']:
            print("\n📜 相关规则:")
            for rule in result['relevant_rules']:
                print(f"  - [{rule['id']}] {rule['content']} (相似度: {rule['similarity']:.3f})")
        
        # 显示Qwen模型分析结果
        qwen_result = result['qwen_analysis']
        print("\n🤖 Qwen模型分析结果:")
        print("="*60)
        
        if 'parsed_result' in qwen_result:
            parsed = qwen_result['parsed_result']
            if 'parse_error' in parsed:
                print(f"❌ JSON解析错误：{parsed['parse_error']}")
                print(f"📄 原始响应：\n{parsed['raw_response']}")
            else:
                print("✅ JSON解析成功：")
                for key, value in parsed.items():
                    print(f"  {key}: {value}")
        
        print("="*60)
        
        print("\n💡 分析提示：")
        print(result['analysis_prompt'])
        
    except Exception as e:
        print(f"❌ 分析过程出错：{e}")


def create_config_from_dict(config_dict: Dict[str, Any]) -> Config:
    """从字典创建配置对象"""
    config = Config()
    for key, value in config_dict.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config


if __name__ == "__main__":
    main()
