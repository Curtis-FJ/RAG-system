import hashlib
import sqlite3
import json
import os
import time
import threading
from typing import List, Optional
from openai import OpenAI
import chromadb.utils.embedding_functions as embedding_functions


class EmbeddingCache:
    """SQLite-based embedding cache for better performance and storage efficiency"""
    
    def __init__(self, cache_file: str):
        self.cache_file = cache_file
        self._lock = threading.Lock()
        self._init_db()
    
    def _init_db(self):
        """Initialize SQLite database with optimized settings"""
        self.conn = sqlite3.connect(self.cache_file, check_same_thread=False)
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA cache_size=-64000")
            
            self.conn.execute('''
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            self.conn.commit()
    
    def get(self, cache_key: str) -> Optional[List[float]]:
        """Get embedding from cache"""
        with self._lock:
            cursor = self.conn.execute(
                'SELECT embedding FROM embeddings WHERE cache_key = ?',
                (cache_key,)
            )
            row = cursor.fetchone()
        if row:
            return json.loads(row[0])
        return None
    
    def set(self, cache_key: str, embedding: List[float]):
        """Store embedding in cache"""
        with self._lock:
            self.conn.execute(
                'INSERT OR REPLACE INTO embeddings (cache_key, embedding) VALUES (?, ?)',
                (cache_key, json.dumps(embedding))
            )
    
    def commit(self):
        """Commit pending transactions"""
        with self._lock:
            self.conn.commit()
    
    def close(self):
        """Close database connection"""
        with self._lock:
            self.conn.close()
    
    def get_count(self) -> int:
        """Get number of cached embeddings"""
        with self._lock:
            cursor = self.conn.execute('SELECT COUNT(*) FROM embeddings')
            return cursor.fetchone()[0]


class QwenEmbeddingFunction(embedding_functions.EmbeddingFunction):
    """
    ChromaDB-compatible Qwen Embedding wrapper
    Features: batch processing + SQLite cache + auto retry + error handling
    """
    
    def __init__(
        self, 
        api_key: str,
        base_url: str,
        model: str,
        cache_file: str,
        batch_size: int,
        max_retries: int
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        
        self.cache = EmbeddingCache(cache_file)
        self._skip_cache = False
        print(f"✅ Embedding缓存已加载，共 {self.cache.get_count()} 条记录")
    
    def set_skip_cache(self, skip_cache: bool):
        """设置是否跳过缓存（用于查询场景）"""
        self._skip_cache = skip_cache
    
    def _get_cache_key(self, text: str) -> str:
        """Generate MD5 cache key for text"""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Call API to get embeddings with retry mechanism"""
        for attempt in range(self.max_retries):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=texts,
                    encoding_format="float"
                )
                sorted_data = sorted(response.data, key=lambda x: x.index)
                return [item.embedding for item in sorted_data]
            except Exception as e:
                print(f"⚠️ Embedding API 调用失败 (尝试 {attempt + 1}/{self.max_retries}): {e}")
                if attempt == self.max_retries - 1:
                    raise e
                time.sleep(2 ** attempt)
        return []
    
    def _embed_with_cache(self, texts: List[str]) -> List[List[float]]:
        """使用缓存的 embedding 生成"""
        results = []
        batch = []
        batch_indices = []
        
        for idx, text in enumerate(texts):
            cache_key = self._get_cache_key(text)
            
            cached = self.cache.get(cache_key)
            if cached is not None:
                results.append((idx, cached))
            else:
                batch.append(text)
                batch_indices.append(idx)
                
                if len(batch) >= self.batch_size:
                    embeddings = self._embed_batch(batch)
                    for i, (orig_idx, emb) in enumerate(zip(batch_indices, embeddings)):
                        self.cache.set(self._get_cache_key(batch[i]), emb)
                        results.append((orig_idx, emb))
                    self.cache.commit()
                    batch = []
                    batch_indices = []
        
        if batch:
            embeddings = self._embed_batch(batch)
            for i, (orig_idx, emb) in enumerate(zip(batch_indices, embeddings)):
                self.cache.set(self._get_cache_key(batch[i]), emb)
                results.append((orig_idx, emb))
            self.cache.commit()
        
        results.sort(key=lambda x: x[0])
        return [emb for _, emb in results]
    
    def _embed_without_cache(self, texts: List[str]) -> List[List[float]]:
        """不使用缓存的 embedding 生成（查询模式）"""
        results = []
        batch = []
        batch_indices = []
        
        for idx, text in enumerate(texts):
            batch.append(text)
            batch_indices.append(idx)
            
            if len(batch) >= self.batch_size:
                embeddings = self._embed_batch(batch)
                for orig_idx, emb in zip(batch_indices, embeddings):
                    results.append((orig_idx, emb))
                batch = []
                batch_indices = []
        
        if batch:
            embeddings = self._embed_batch(batch)
            for orig_idx, emb in zip(batch_indices, embeddings):
                results.append((orig_idx, emb))
        
        results.sort(key=lambda x: x[0])
        return [emb for _, emb in results]
    
    def __call__(self, input: List[str]) -> List[List[float]]:
        """
        ChromaDB calls this method
        
        Args:
            input: List of texts
            
        Returns:
            List of embedding vectors
        """
        if not input:
            return []
        
        if self._skip_cache:
            return self._embed_without_cache(input)
        else:
            return self._embed_with_cache(input)
