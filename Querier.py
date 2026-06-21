import json
import os
import re
from typing import List, Dict, Any, Tuple, Optional
from RAG import SecurityRuleRetriever
from QueryOptimizer import QueryOptimizer
from api_loader import get_api_key, get_base_url
from agent.utils import load_rules_from_json as _load_rules_from_json_util


class Config:
    """统一配置管理类"""
    
    def __init__(self):
        self.api_key = get_api_key()
        self.base_url = get_base_url()
        
        # 查询优化模型配置
        self.query_model = "Qwen/Qwen3.5-35B-A3B"
        self.stream_query = False
        self.query_system_prompt = '''你是一个查询解析助手，负责分析用户的违规查询请求。
请从用户查询中提取以下信息，并以 JSON 格式返回：
{
    "optimized_query": "优化后的查询语句，用于语义检索相关规则",
    "query_type": "查询类型，区分违规检查和规则查询",
    "date_filter": "日期过滤，用于筛选特定日期的记录",
    "category_filter": "规则分类过滤，用于筛选特定类别的规则",
    "need_all_rules": "判断是否需要获取所有规则"
}

【重要约束】
1. query_type 字段：只能为 'violation_check'（违规检查）或 'rule_query'（规则查询）
2. date_filter 字段：格式为 'YYYY-MM-DD'。当出现'到'或'至'等范围描述时，需要展开为从起始日期到结束日期的每一天（含首尾），用','分隔。例如'2022年9月1日 到 30 日'应展开为'2022-09-01,2022-09-02,...,2022-09-30'。无日期则为空字符串''
3. category_filter 字段：仅当用户查询中明确提及"道路安全"、"消防安全"、"车辆管理"或"人员管理"这些具体类别名称时，才填入对应类别，针对多个类别，可采用','连接多个类别字段；若用户未提及任何具体类别名称，则该字段必须为空字符串''。不要根据查询内容推测类别。
4. need_all_rules 字段：值为 true 或 false。当用户查询中包含以下任一表述时必须设置为 true："所有规则"、"全部规则"、"所有违规"、"任何违规"、"全部违规"、"所有违规记录"、"任何违规记录"、"全部违规记录"、"今日违规"、"当日违规"、"今天违规"、"今日违规记录"、"当日违规记录"。只有当用户查询特定对象、特定地点或特定类别的违规时才为 false。无法判断时默认 false
5. optimized_query 字段：提取用户查询的核心语义，用于 RAG 检索相关规则
6. 确保输出是合法的 JSON 格式，键名必须与上述一致

【处理逻辑】
- 如果 need_all_rules = true：忽略 category_filter 和 optimized_query，返回所有规则
- 如果 need_all_rules = false 且 category_filter 不为空：按类别筛选规则（支持多个类别）
- 如果 need_all_rules = false 且 category_filter 为空：使用 optimized_query 进行 RAG 语义检索
由于上述处理逻辑，所以对于'need_all_rules'和'category_filter'字段的具体值判断要十分严谨
'''
        
        # RAG 配置
        self.rules_json_path = "database/rules.json"
        self.rules_db_path = "database/security_rules_db"
        self.embedding_model = "Qwen/Qwen3-Embedding-8B"
        self.embedding_cache_file = "database/embedding_cache.db"
        self.embedding_batch_size = 10
        self.max_retries = 3
        self.rag_collection_name = "rules"
        self.retrieve_n_results = 3
        self.similarity_threshold_ratio = 0.6
        
        # 结果存储路径
        self.save_path = "results"
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'base_url': self.base_url,
            'query_model': self.query_model,
            'query_system_prompt': self.query_system_prompt,
            'rules_json_path': self.rules_json_path,
            'rules_db_path': self.rules_db_path,
            'embedding_model': self.embedding_model,
            'embedding_cache_file': self.embedding_cache_file,
            'embedding_batch_size': self.embedding_batch_size,
            'max_retries': self.max_retries,
            'rag_collection_name': self.rag_collection_name,
            'retrieve_n_results': self.retrieve_n_results,
            'similarity_threshold_ratio': self.similarity_threshold_ratio,
            'save_path': self.save_path
        }


class ViolationQuerier:
    """违规查询系统：解析用户查询 + 检索规则 + 查询违规记录"""
    
    def __init__(self, config: Config, retriever: SecurityRuleRetriever = None):
        """
        初始化违规查询系统
        
        Args:
            config: 配置对象
            retriever: 外部传入的规则检索器（可选，用于共享实例避免重复初始化）
        """
        self.config = config
        
        # 初始化查询优化器
        self.query_optimizer = QueryOptimizer(
            api_key=config.api_key,
            base_url=config.base_url
        )
        
        # 初始化 RAG 检索器（支持外部传入共享实例）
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
        self.similarity_threshold_ratio = config.similarity_threshold_ratio
        
        # 初始化规则库（仅当使用内部创建的 retriever 时才初始化）
        if not self._external_retriever:
            rules = _load_rules_from_json_util(config.rules_json_path, format_type='querier')
            self._initialize_rules_database(rules)
        
        # 使用 retriever 中的规则映射字典
        self.rules_dict = self.retriever.rules_dict
        self.category_to_rule_ids = self.retriever.category_to_rule_ids
    
    def _initialize_rules_database(self, rules: List[dict]):
        """初始化规则数据库"""
        if rules:
            self.retriever.add_rules(rules)
            print(f"✅ 规则库初始化完成，共 {self.retriever.get_rule_count()} 条规则")
    
    def _get_all_rule_ids(self) -> List[str]:
        """获取所有规则 ID"""
        return list(self.rules_dict.keys())
    
    def _get_rule_info_by_id(self, rule_id: str, fields: List[str] = None) -> Dict[str, Any]:
        """
        根据规则 ID 获取规则的指定字段信息
        
        Args:
            rule_id: 规则 ID
            fields: 需要返回的字段列表，默认为 None（返回除 id 外的所有字段）
                   可选字段：content, category, time_range, location_tags, target_objects, severity
            
        Returns:
            dict: 包含指定字段的规则信息
        """
        rule = self.rules_dict.get(rule_id, {})
        if not rule:
            return {'error': '未知规则'}
        
        # 如果没有指定 fields，返回除 id 外的所有字段
        if fields is None:
            return {
                'content': rule.get('content', '未找到'),
                'category': rule.get('category', '未找到'),
                'time_range': rule.get('time_range', '未找到'),
                'location_tags': rule.get('location_tags', '未找到'),
                'target_objects': rule.get('target_objects', '未找到'),
                'severity': rule.get('severity', '未找到')
            }
        
        result = {}
        for field in fields:
            result[field] = rule.get(field, '未找到')
        
        return result
    
    def retrieve_relevant_rules(self, query_info: Dict[str, Any]) -> List[str]:
        """
        根据查询信息检索相关规则 ID
        
        Args:
            query_info: 优化后的查询信息
            
        Returns:
            List[str]: 相关规则 ID 列表
        """
        # 如果需要所有规则，直接返回所有规则 ID
        if query_info.get('need_all_rules', False):
            return self._get_all_rule_ids()
        
        # 如果有分类过滤，按分类筛选（支持多个类别，用逗号分隔）
        category_filter = query_info.get('category_filter', '')
        if category_filter:
            # 解析类别列表（支持逗号分隔的多个类别）
            categories = [cat.strip() for cat in category_filter.replace('，', ',').split(',') if cat.strip()]
            rule_ids = []
            for cat in categories:
                rule_ids.extend(self.category_to_rule_ids.get(cat, []))
            
            if not rule_ids:
                print(f"⚠️ 指定类别下无规则：{categories}")
            
            return rule_ids
        
        # 使用 RAG 进行语义检索
        optimized_query = query_info.get('optimized_query', '')
        if optimized_query:
            results = self.retriever.retrieve(
                query_text=optimized_query,
                current_time=None,
                current_location="",
                n_results=self.config.retrieve_n_results
            )

            if not results:
                filtered_results = []
            else:
                max_similarity = max(r.get('similarity', 0) for r in results)
                
                threshold = max_similarity * self.similarity_threshold_ratio
                
                filtered_results = [
                    r['id'] for r in results 
                    if r.get('similarity', 0) >= threshold
                ]
            
            return filtered_results
        
        return []
    
    def parse_filename(self, filename: str) -> Optional[Dict[str, Any]]:
        """
        解析结果文件名，提取时间和违规信息
        
        Args:
            filename: 文件名，如 "jiankong_15-59-59_True_Rule-4_Rule-5.json"
            
        Returns:
            dict: 解析后的信息
        """
        # 移除 .json 后缀
        name = filename.replace('.json', '')
        
        # 使用正则表达式解析
        # 格式：图片名_时间_是否违规_规则id
        pattern = r'^(.+)_(\d{2}-\d{2}-\d{2})_(True|False)(?:_(.+))?$'
        match = re.match(pattern, name)
        
        if match:
            image_name = match.group(1)
            time_str = match.group(2).replace('-', ':')
            is_violation = match.group(3) == 'True'
            rule_ids_str = match.group(4) or ''
            rule_ids = rule_ids_str.split('_') if rule_ids_str else []
            
            return {
                'image_name': image_name,
                'time': time_str,
                'is_violation': is_violation,
                'rule_ids': rule_ids
            }
        
        return None
    
    def scan_results_folder(self, date_filter: str) -> List[Dict[str, Any]]:
        """
        扫描结果文件夹，获取所有违规记录
        
        Args:
            date_filter: 日期过滤，格式如 "2022-09-29"
            
        Returns:
            List[Dict]: 违规记录列表
        """
        results_path = self.config.save_path
        records = []
        
        if not os.path.exists(results_path):
            print(f"⚠️ 结果文件夹不存在：{results_path}")
            return records
        
        # 如果有日期过滤，直接定位到对应的三层路径（支持多个日期）
        if date_filter:
            # 解析日期列表（支持逗号分隔的多个日期）
            dates = [d.strip() for d in date_filter.split(',') if d.strip()]
            
            for single_date in dates:
                try:
                    year, month, day = single_date.split('-')
                    target_path = os.path.join(results_path, year, month, day)
                    
                    if not os.path.exists(target_path):
                        print(f"⚠️ 指定日期无记录：{single_date}")
                        continue
                    
                    # 扫描该日期的文件夹
                    self._scan_date_folder(target_path, single_date, records)
                except ValueError:
                    print(f"⚠️ 日期格式错误：{single_date}，应为'YYYY-MM-DD'格式")
        else:
            # 没有日期过滤，默认查询当天的记录
            from datetime import datetime
            today = datetime.now()
            year = today.strftime("%Y")
            month = today.strftime("%m")
            day = today.strftime("%d")
            today_date = today.strftime("%Y-%m-%d")
            
            target_path = os.path.join(results_path, year, month, day)
            
            if not os.path.exists(target_path):
                print(f"ℹ️  当天（{today_date}）无违规记录")
                return records
            
            print(f"📅 未指定日期，默认查询当天（{today_date}）的违规记录")
            self._scan_date_folder(target_path, today_date, records)
        
        return records
    
    def _scan_date_folder(self, date_path: str, folder_date: str, records: List[Dict[str, Any]]):
        """
        扫描单个日期文件夹中的所有 JSON 文件
        
        Args:
            date_path: 日期文件夹路径
            folder_date: 日期字符串，格式如 "2022-09-29"
            records: 记录列表（用于存储结果）
        """
        for filename in os.listdir(date_path):
            if not filename.endswith('.json'):
                continue
            
            # 解析文件名
            file_info = self.parse_filename(filename)
            if not file_info:
                continue
            
            # 只记录违规的文件
            if not file_info['is_violation']:
                continue
            
            # 读取 JSON 文件获取详细信息
            file_path = os.path.join(date_path, filename)
            with open(file_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            records.append({
                'date': folder_date,
                'time': file_info['time'],
                'location': json_data.get('vlm_analysis', {}).get('location', '未知地点'),
                'rule_ids': file_info['rule_ids'],
                'image_name': file_info['image_name'],
                'file_path': file_path,
                'description': json_data.get('vlm_analysis', {}).get('description', '')
            })
    
    def query_violations(self, user_query: str) -> Dict[str, Any]:
        """
        查询违规记录或规则信息
        
        Args:
            user_query: 用户查询语句
            
        Returns:
            dict: 查询结果
        """
        print(f"\n🔍 正在处理查询：{user_query}")
        
        # 1. 优化查询
        print("📊 正在优化查询语句...")
        query_info = self.query_optimizer.optimize_query(
            prompt=user_query,
            model=self.config.query_model,
            stream=self.config.stream_query,
            system_prompt=self.config.query_system_prompt
        )
        query_type = query_info.get('query_type', 'violation_check')
        print(f"   优化后的查询：{query_info.get('optimized_query', user_query)}")
        print(f"   查询类型：{query_type}")
        print(f"   日期过滤：{query_info.get('date_filter', '无')}")
        print(f"   分类过滤：{query_info.get('category_filter', '无')}")
        print(f"   是否需要所有规则：{query_info.get('need_all_rules', False)}")

        # 2. 检索相关规则
        print("📚 正在检索相关规则...")
        relevant_rule_ids = self.retrieve_relevant_rules(query_info)
        print(f"   相关规则 ID：{relevant_rule_ids}")
        
        # 根据查询类型执行不同逻辑
        if query_type == 'rule_query':
            # 规则查询：只返回规则信息
            rules_info = []
            for rule_id in relevant_rule_ids:
                rule_info = self._get_rule_info_by_id(rule_id, fields=['content', 'category'])
                rules_info.append({
                    'rule_id': rule_id,
                    **rule_info
                })
            
            return {
                'user_query': user_query,
                'query_info': query_info,
                'query_type': query_type,
                'total_rules': len(rules_info),
                'rules': rules_info
            }
        elif query_type == 'violation_check':
            # 违规检查：正常执行违规查询流程
            # 3. 扫描结果文件夹
            print("📁 正在扫描违规记录...")
            date_filter = query_info.get('date_filter', '')
            records = self.scan_results_folder(date_filter)
            
            # 4. 根据规则 ID 过滤记录
            filtered_records = []
            for record in records:
                # 检查记录中的规则 ID 是否与检索到的规则 ID 有交集
                record_rule_ids = set(record['rule_ids'])
                query_rule_ids = set(relevant_rule_ids)
                
                if record_rule_ids & query_rule_ids:  # 有交集
                    # 添加匹配的规则详情
                    matched_rules = []
                    for rule_id in record['rule_ids']:
                        if rule_id in relevant_rule_ids:
                            rule_info = self._get_rule_info_by_id(rule_id, fields=['content', 'category'])
                            matched_rules.append({
                                'rule_id': rule_id,
                                **rule_info
                            })
                    record['matched_rules'] = matched_rules
                    filtered_records.append(record)
            
            # 5. 构建返回结果
            return {
                'user_query': user_query,
                'query_info': query_info,
                'query_type': query_type,
                'total_violations': len(filtered_records),
                'violations': filtered_records
            }
        
        return {
                'user_query': user_query,
                'query_info': query_info,
                'query_type': query_type,
                'total_violations': 0,
                'violations': []
        }
    
    def format_result(self, result: Dict[str, Any]) -> str:
        """
        格式化查询结果为可读文本
        
        Args:
            result: 查询结果
            
        Returns:
            str: 格式化后的文本
        """
        output = []
        output.append("\n" + "="*60)
        
        query_type = result.get('query_type', 'violation_check')
        
        if query_type == 'rule_query':
            # 规则查询结果
            output.append("📜 规则查询结果")
            output.append("="*60)
            
            total = result.get('total_rules', 0)
            if total == 0:
                output.append("ℹ️ 未找到相关规则")
            else:
                output.append(f"📚 共找到 {total} 条相关规则：\n")
                
                for i, rule in enumerate(result.get('rules', []), 1):
                    output.append(f"【规则 {i}】")
                    output.append(f"  🆔 规则 ID：{rule['rule_id']}")
                    output.append(f"  📖 规则内容：{rule.get('content', '未找到')}")
                    output.append(f"  🏷️  规则分类：{rule.get('category', '未找到')}")
                    output.append("")
        elif query_type == 'violation_check':
            # 违规检查结果
            output.append("📋 违规查询结果")
            output.append("="*60)
            
            total = result.get('total_violations', 0)
            if total == 0:
                output.append("✅ 未发现违规记录")
            else:
                output.append(f"⚠️ 共发现 {total} 条违规记录：\n")
                
                for i, record in enumerate(result.get('violations', []), 1):
                    output.append(f"【记录 {i}】")
                    output.append(f"  📍 地点：{record['location']}")
                    output.append(f"  📅 日期：{record['date']}")
                    output.append(f"  ⏰ 时间：{record['time']}")
                    output.append(f"  🖼️  图片名称：{record['image_name']}")
                    output.append(f"  🚫 违规规则：")
                    
                    for rule in record.get('matched_rules', []):
                        output.append(f"     - [{rule['rule_id']}] {rule.get('content', '未找到')}（{rule.get('category', '未找到')}）")
                    
                    output.append("")
        else:
            output.append(f"⚠️ 未知查询类型：{query_type}")
        
        output.append("="*60)
        return "\n".join(output)


def main():
    """主函数：演示违规查询流程"""
    
    # 创建统一配置
    config = Config()
    
    # 打印配置信息
    print("🔧 系统配置信息：")
    print("="*60)
    config_dict = config.to_dict()
    for key, value in config_dict.items():
        print(f"{key}: {value}")
    print("="*60)
    
    # 创建查询器实例
    querier = ViolationQuerier(config)
    
    # 获取用户输入
    print("\n🔍 违规查询系统")
    print("支持查询示例：")
    print("  - 2022年9月29日有没有违规问题")
    print("  - 2022年9月29日有没有道路安全违规问题")
    print("  - 有没有消防安全违规")
    print("-"*60)
    
    while True:
        user_query = input("\n请输入查询语句（输入 'q' 退出）：").strip()
        
        if user_query.lower() == 'q':
            print("👋 退出查询系统")
            break
        
        if not user_query:
            print("⚠️ 请输入有效的查询语句")
            continue
        
        try:
            # 执行查询
            result = querier.query_violations(user_query)
            
            # 格式化输出结果
            print(querier.format_result(result))
            
        except Exception as e:
            print(f"❌ 查询过程出错：{e}")


if __name__ == "__main__":
    main()
