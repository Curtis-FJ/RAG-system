import chromadb
from chromadb.config import Settings
from Emb import QwenEmbeddingFunction
from typing import List, Dict
import json
import time
from agent.utils import is_time_in_range as _is_time_in_range_util


class SecurityRuleRetriever:
    """安防规则检索器：支持增量更新 + 元数据过滤 + 跨天时间处理"""
    
    def __init__(
        self,
        db_path: str,
        collection_name: str,
        api_key: str,
        base_url: str,
        embedding_model: str,
        embedding_batch_size: int,
        embedding_cache_file: str,
        max_retries: int
    ):
        # 初始化带缓存的 Embedding 函数
        self.embedding_func = QwenEmbeddingFunction(
            api_key=api_key,
            base_url=base_url,
            model=embedding_model,
            batch_size=embedding_batch_size,
            cache_file=embedding_cache_file,
            max_retries=max_retries
        )
        
        # 初始化 ChromaDB
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_func
        )
        
        # 规则映射字典（用于 Querier）
        self.rules_dict: Dict[str, Dict] = {}
        self.category_to_rule_ids: Dict[str, List[str]] = {}
    
    def _get_rule_content(self, rule_id: str) -> str:
        """获取数据库中已存储的规则内容"""
        result = self.collection.get(ids=[rule_id])
        if result['ids'] and result['documents']:
            return result['documents'][0]
        return None
    
    def _rule_exists(self, rule_id: str) -> bool:
        """检查规则是否已存在（用于增量更新）"""
        result = self.collection.get(ids=[rule_id])
        return len(result['ids']) > 0
    
    def add_rules(self, rules: List[Dict], force_update: bool = False):
        """
        批量添加规则（支持增量更新和内容检测）
        
        Args:
            rules: 规则列表，每个规则需包含 {id, content, metadata}
            force_update: 是否强制更新已存在的规则（忽略内容是否变化）
        """
        ids_to_add, documents_to_add, metadatas_to_add = [], [], []
        ids_to_update, documents_to_update, metadatas_to_update = [], [], []
        
        for rule in rules:
            rule_id = rule['id']
            rule_content = rule['content']
            rule_metadata = rule.get('metadata', {})
            
            # 检查规则是否存在
            rule_exists = self._rule_exists(rule_id)
            
            if not rule_exists:
                # 规则不存在，直接添加
                ids_to_add.append(rule_id)
                documents_to_add.append(rule_content)
                metadatas_to_add.append(rule_metadata)
            elif force_update:
                # 强制更新模式
                ids_to_update.append(rule_id)
                documents_to_update.append(rule_content)
                metadatas_to_update.append(rule_metadata)
            else:
                # 检查规则内容是否发生变化
                existing_content = self._get_rule_content(rule_id)
                if existing_content != rule_content:
                    # 内容发生变化，需要更新
                    ids_to_update.append(rule_id)
                    documents_to_update.append(rule_content)
                    metadatas_to_update.append(rule_metadata)
                    print(f"🔄 规则 {rule_id} 内容发生变化，准备更新")
                else:
                    # 内容和 ID 都未变化，跳过
                    print(f"⏭️ 规则 {rule_id} 未发生变化，跳过")
            
            # 更新规则映射字典
            self._update_rule_mappings(rule_id, rule_content, rule_metadata)
        
        # 处理新规则添加
        if ids_to_add:
            self.collection.add(
                ids=ids_to_add,
                documents=documents_to_add,
                metadatas=metadatas_to_add
            )
            print(f"✅ 成功添加 {len(ids_to_add)} 条新规则")
        
        if ids_to_update:
            self.collection.update(
                ids=ids_to_update,
                documents=documents_to_update,
                metadatas=metadatas_to_update
            )
            print(f"✅ 成功更新 {len(ids_to_update)} 条规则")
        
        # 汇总报告
        total_processed = len(ids_to_add) + len(ids_to_update)
        total_skipped = len(rules) - total_processed
        if total_processed > 0:
            print(f"✅ 本次共处理 {total_processed} 条规则（新增{len(ids_to_add)}，更新{len(ids_to_update)}）")
        if total_skipped > 0:
            print(f"⏭️ 跳过 {total_skipped} 条未变化的规则")
        if total_processed == 0 and total_skipped == 0:
            print("✅ 无规则需要处理")
    
    def _update_rule_mappings(self, rule_id: str, rule_content: str, metadata: Dict):
        """
        更新规则映射字典
        
        Args:
            rule_id: 规则ID
            rule_content: 规则内容
            metadata: 规则元数据
        """
        # 从 metadata 重建原始规则格式
        time_start = metadata.get('time_start', 0)
        time_end = metadata.get('time_end', 24)
        time_start_minute = metadata.get('time_start_minute', 0)
        time_end_minute = metadata.get('time_end_minute', 0)
        time_range = f"{time_start:02d}:{time_start_minute:02d}-{time_end:02d}:{time_end_minute:02d}"
        
        # 构建 rules_dict 中的规则对象（原始格式）
        rule_obj = {
            'id': rule_id,
            'content': rule_content,
            'category': metadata.get('category', '其他'),
            'time_range': time_range,
            'location_tags': metadata.get('location_tags', []),
            'target_objects': metadata.get('target_objects', []),
            'severity': metadata.get('severity', 'MEDIUM')
        }
        self.rules_dict[rule_id] = rule_obj
        
        # 更新 category_to_rule_ids
        category = metadata.get('category', '')
        if category:
            if category not in self.category_to_rule_ids:
                self.category_to_rule_ids[category] = []
            if rule_id not in self.category_to_rule_ids[category]:
                self.category_to_rule_ids[category].append(rule_id)
    
    def retrieve(
        self, 
        query_text: str, 
        current_time: time.struct_time,
        current_location: str,
        n_results: int
    ) -> List[Dict]:
        """
        混合检索：元数据过滤 + 语义检索
        
        Args:
            query_text: 查询文本
            current_time: time.struct_time 时间结构对象
            current_location: 当前地点
            n_results: 返回结果数量
            
        Returns:
            检索到的规则列表
        """
        self.embedding_func.set_skip_cache(True)
        
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results * 2,
            include=["documents", "metadatas", "distances"]
        )
        
        self.embedding_func.set_skip_cache(False)
        
        filtered_rules = []
        for i in range(len(results['ids'][0])):
            metadata = results['metadatas'][0][i]
            
            if current_time is not None:
                time_start = metadata.get('time_start', 0)
                time_end = metadata.get('time_end', 24)
                time_start_minute = metadata.get('time_start_minute', 0)
                time_end_minute = metadata.get('time_end_minute', 0)
                current_hour = current_time.tm_hour
                current_minute = current_time.tm_min
                time_range_str = f"{time_start:02d}:{time_start_minute:02d}-{time_end:02d}:{time_end_minute:02d}"
                if not _is_time_in_range_util(current_hour, current_minute, time_range_str):
                    continue
            
            rule = {
                "id": results['ids'][0][i],
                "content": results['documents'][0][i],
                "metadata": metadata,
                "similarity": 1 - results['distances'][0][i]
            }
            filtered_rules.append(rule)
        
        filtered_rules.sort(key=lambda x: x['similarity'], reverse=True)
        return filtered_rules[:n_results]
    
    def get_rule_count(self) -> int:
        """获取规则库中的规则数量"""
        return self.collection.count()
