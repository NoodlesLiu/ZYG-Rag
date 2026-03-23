#!/usr/bin/env python3
"""
RAG周报生成系统 - Render部署版
简化配置，使用环境变量
"""

import os
import sys
import json
import asyncio
from typing import List, Dict
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

app = FastAPI(title="RAG周报生成系统", version="3.0.0")

# CORS - 允许所有来源
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============ 配置 ============
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "zhangyouguo")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

print(f"🔑 PINECONE_API_KEY: {'已设置' if PINECONE_API_KEY else '未设置'}")
print(f"🔑 QWEN_API_KEY: {'已设置' if QWEN_API_KEY else '未设置'}")

# ============ 数据模型 ============
class GenerateRequest(BaseModel):
    schedule_input: str
    top_k: int = 3

class GenerateResponse(BaseModel):
    report_entry: str
    similar_cases: List[Dict]
    confidence: float
    processing_time: float
    method: str

class HealthResponse(BaseModel):
    status: str
    pinecone_connected: bool
    qwen_available: bool
    vector_count: int
    version: str

# ============ 嵌入向量生成 ============
class EmbeddingGenerator:
    def __init__(self):
        self.qwen_api_key = QWEN_API_KEY
        self.use_qwen = bool(self.qwen_api_key)
    
    async def generate(self, text: str) -> List[float]:
        if self.use_qwen:
            try:
                return await self._qwen_embedding(text)
            except Exception as e:
                print(f"Qwen embedding失败: {e}, 使用本地embedding")
                return self._local_embedding(text)
        else:
            return self._local_embedding(text)
    
    async def _qwen_embedding(self, text: str) -> List[float]:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{QWEN_BASE_URL}/embeddings",
                headers={
                    "Authorization": f"Bearer {self.qwen_api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "text-embedding-v3",
                    "input": text
                }
            )
            
            if response.status_code == 200:
                data = response.json()
                if "data" in data and len(data["data"]) > 0:
                    return data["data"][0]["embedding"]
                else:
                    raise Exception(f"Unexpected response format: {data}")
            else:
                raise Exception(f"API错误: {response.status_code} - {response.text}")
    
    def _local_embedding(self, text: str) -> List[float]:
        import hashlib
        import re
        
        keywords = set()
        for kw in ['拜访', '接待', '参加', '会议', '汇报', '调研', '审议', '评审', '集团', '军团', '城市', '政法']:
            if kw in text:
                keywords.add(kw)
        
        brackets = re.findall(r'【(.*?)】', text)
        for content in brackets:
            if '主题' in content:
                theme = content.replace('主题', '').strip()
                keywords.update(theme.split())
        
        keyword_str = ''.join(sorted(keywords))
        hash_val = hashlib.md5(keyword_str.encode()).hexdigest()
        
        vector = []
        for i in range(0, len(hash_val), 2):
            val = int(hash_val[i:i+2], 16) / 255.0
            vector.append(val)
        
        while len(vector) < 1536:
            vector.extend(vector[:min(1536 - len(vector), len(vector))])
        
        return vector[:1536]

# ============ Pinecone客户端 ============
class PineconeClient:
    def __init__(self):
        self.api_key = PINECONE_API_KEY
        self.index_name = PINECONE_INDEX_NAME
        self.pc = None
        self.index = None
        self.initialized = False
    
    def initialize(self):
        if not self.api_key:
            print("⚠️ PINECONE_API_KEY未设置")
            return False
        
        try:
            from pinecone import Pinecone
            self.pc = Pinecone(api_key=self.api_key)
            indexes = [i.name for i in self.pc.list_indexes()]
            
            if self.index_name not in indexes:
                print(f"📝 创建索引 '{self.index_name}'...")
                self.pc.create_index(
                    self.index_name,
                    dimension=1024,
                    metric='cosine',
                    spec={'serverless': {'cloud': 'aws', 'region': 'us-east-1'}}
                )
            
            self.index = self.pc.Index(self.index_name)
            self.initialized = True
            print(f"✅ Pinecone已连接")
            return True
            
        except Exception as e:
            print(f"❌ Pinecone错误: {e}")
            return False
    
    def upsert(self, vectors: List[Dict]):
        if not self.initialized or not self.index:
            return False
        try:
            self.index.upsert(vectors=vectors)
            return True
        except Exception as e:
            print(f"插入失败: {e}")
            return False
    
    def query(self, vector: List[float], top_k: int = 3) -> List[Dict]:
        if not self.initialized or not self.index:
            return []
        try:
            result = self.index.query(
                vector=vector,
                top_k=top_k,
                include_metadata=True
            )
            
            matches = []
            for match in result.matches:
                matches.append({
                    'id': match.id,
                    'score': match.score,
                    'metadata': match.metadata
                })
            return matches
        except Exception as e:
            print(f"查询失败: {e}")
            return []
    
    def get_stats(self) -> Dict:
        if not self.initialized or not self.index:
            return {}
        try:
            stats = self.index.describe_index_stats()
            return {'totalVectorCount': stats.total_vector_count}
        except Exception as e:
            return {}

# ============ Qwen客户端 ============
class QwenClient:
    def __init__(self):
        self.api_key = QWEN_API_KEY
        self.available = bool(self.api_key)
    
    async def generate(self, prompt: str, temperature: float = 0.3) -> str:
        if not self.available:
            raise ValueError("QWEN_API_KEY未设置")
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{QWEN_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "qwen-plus",
                    "messages": [
                        {"role": "system", "content": "你是张友国的AI助理，将日程转换为周报条目。输出简洁，不超过25字。"},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 100
                }
            )
            
            if response.status_code == 200:
                data = response.json()
                return data["choices"][0]["message"]["content"].strip()
            else:
                raise Exception(f"API错误: {response.status_code} - {response.text}")

# ============ RAG系统 ============
class RAGSystem:
    def __init__(self):
        self.pinecone = PineconeClient()
        self.qwen = QwenClient()
        self.embedding = EmbeddingGenerator()
        self.training_data_loaded = False
    
    async def initialize(self):
        print("🚀 初始化RAG系统...")
        self.pinecone.initialize()
        if not self.training_data_loaded:
            await self.load_training_data()
        print("✅ 系统初始化完成")
    
    async def load_training_data(self, filepath: str = "training_data_265.json"):
        """加载训练数据 - 从文件或内嵌数据"""
        
        # 尝试多个路径
        paths_to_try = [
            filepath,
            "/Users/admin/Desktop/rag-system/training_data_265.json",
            "/app/training_data_265.json",
            "./training_data_265.json"
        ]
        
        data = None
        for path in paths_to_try:
            if os.path.exists(path):
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    print(f"✅ 从 {path} 加载 {len(data)} 条数据")
                    break
                except Exception as e:
                    print(f"⚠️ 读取 {path} 失败: {e}")
        
        if data is None:
            print("⚠️ 未找到训练数据文件，使用内嵌数据")
            data = self._get_embedded_training_data()
        
        # 检查已有数据
        if self.pinecone.initialized:
            stats = self.pinecone.get_stats()
            current_count = stats.get('totalVectorCount', 0)
            print(f"📊 Pinecone当前有 {current_count} 条数据，目标 {len(data)} 条")
            
            if current_count >= len(data):
                print("✅ 数据已存在，跳过加载")
                self.training_data_loaded = True
                return
        
        print(f"📝 加载 {len(data)} 条训练数据到Pinecone...")
        
        vectors = []
        for i, item in enumerate(data):
            embedding = await self.embedding.generate(item['input'])
            
            vectors.append({
                "id": f"case_{i}",
                "values": embedding,
                "metadata": {
                    "input": item['input'],
                    "output": item['output'],
                    "rules": json.dumps(item.get('rules', []))
                }
            })
            
            if len(vectors) >= 50:
                if self.pinecone.initialized:
                    self.pinecone.upsert(vectors)
                vectors = []
                print(f"  已上传 {i+1}/{len(data)}")
        
        if vectors and self.pinecone.initialized:
            self.pinecone.upsert(vectors)
        
        self.training_data_loaded = True
        print("✅ 训练数据加载完成")
    
    def _get_embedded_training_data(self) -> List[Dict]:
        """内嵌训练数据（降级方案）"""
        return [
            {
                "input": "【时间】14：00-15：00【主题】华为安徽政企业务部长朱江华来访【地点】小镇A2-301",
                "output": "接待华为安徽政企业务部长朱江华",
                "rules": ["来访→接待", "省略地点", "保留职务+姓名"]
            },
            {
                "input": "【时间】9：00-10：00【主题】拜访安徽省数据局王局长【参会人】王振，李明涛，李玉【地点】安徽省政务大厦",
                "output": "拜访安徽省数据局王爱学局长，向王局长汇报了近期新技术的发展",
                "rules": ["补充完整姓名", "补充汇报内容", "简化同行人"]
            },
            {
                "input": "【时间】17：40-18：10【主题】城市军团应收及回款工作计划专题汇报会【参会人】晓如总、段大为等",
                "output": "参加晓如总组织的应收及回款工作计划专题汇报会",
                "rules": ["提取组织者", "备注信息不体现", "简化参会人"]
            },
            {
                "input": "【时间】16:00-19:00【主题】玄武区区委书记闵书记一行讯飞调研",
                "output": "与江苏大区马慧婷，王彬彬接待玄武区区委书记闵书记一行",
                "rules": ["提取同行者", "简化来访方", "调研→接待"]
            }
        ]
    
    def build_prompt(self, schedule_input: str, similar_cases: List[Dict]) -> str:
        cases_text = ""
        for i, case in enumerate(similar_cases[:3], 1):
            metadata = case.get('metadata', {})
            cases_text += f"""
案例{i}：
输入：{metadata.get('input', 'N/A')[:100]}
输出：{metadata.get('output', 'N/A')}
要点：{metadata.get('rules', '无')}
---
"""
        
        return f"""你是一位专业的周报撰写助手。请严格参照以下历史案例的格式和风格，为当前日程生成周报条目。

【历史案例 - 必须模仿其格式】{cases_text}

【当前日程】
{schedule_input}

【关键规则】
1. 格式模仿：参照历史案例的"输出"格式
2. 拜访类：写"拜访XX局局长XXX"
3. 会议类：大会议写"参加XX组织的XX会"
4. 沟通类：一对一写"与XXX工作沟通"
5. 接待类：写"接待XXX一行"
6. 人名处理：保留职务+姓名
7. 长度限制：严格控制在25字以内

【人名替换规则】
- "庆峰"、"刘庆峰" → 必须替换为"刘总"
- "晓如"、"吴晓如" → 保留"晓如总"

【输出要求】
- 直接输出周报条目文字，不要解释
- 不要加序号、不要加引号

周报条目："""
    
    async def generate(self, schedule_input: str, top_k: int = 3) -> Dict:
        start_time = datetime.now()
        
        query_vector = await self.embedding.generate(schedule_input)
        similar_cases = self.pinecone.query(query_vector, top_k=top_k) if self.pinecone.initialized else []
        
        prompt = self.build_prompt(schedule_input, similar_cases)
        try:
            report_entry = await self.qwen.generate(prompt)
            method = 'qwen'
        except Exception as e:
            print(f"Qwen生成失败: {e}, 使用规则生成")
            report_entry = self._rule_generate(schedule_input)
            method = 'rule'
        
        confidence = similar_cases[0]['score'] if similar_cases else 0.5
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return {
            "report_entry": report_entry,
            "similar_cases": similar_cases,
            "confidence": confidence,
            "processing_time": processing_time,
            "method": method
        }
    
    def _rule_generate(self, schedule_input: str) -> str:
        import re
        theme_match = re.search(r'【主题】(.+?)(?=【|$)', schedule_input)
        theme = theme_match.group(1).strip() if theme_match else "工作会议"
        theme = re.sub(r'^(省内|市内)', '', theme)
        theme = theme[:20]
        return f"参加{theme}"

# ============ 初始化 ============
rag_system = RAGSystem()

@app.on_event("startup")
async def startup():
    await rag_system.initialize()

# ============ API接口 ============
@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    try:
        result = await rag_system.generate(request.schedule_input, request.top_k)
        return GenerateResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health", response_model=HealthResponse)
async def health():
    stats = rag_system.pinecone.get_stats() if rag_system.pinecone.initialized else {}
    return HealthResponse(
        status="ok",
        pinecone_connected=rag_system.pinecone.initialized,
        qwen_available=rag_system.qwen.available,
        vector_count=stats.get('totalVectorCount', 0),
        version="3.0.0 (Render版)"
    )

@app.get("/")
async def root():
    return {
        "message": "RAG周报生成系统 - Render部署版",
        "docs": "/docs",
        "endpoints": ["/generate", "/health"],
        "pinecone": rag_system.pinecone.initialized,
        "qwen": rag_system.qwen.available
    }

# ============ 启动 ============
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
