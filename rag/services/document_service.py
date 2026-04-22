# 文档解析服务
# 功能：读取 PDF/DOCX/TXT 文件，将内容切分成小块（chunks）
# 依赖：langchain_community

import os
from typing import List


class DocumentService:
    """文档解析服务 - 负责文档加载和分块"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        初始化
        
        Args:
            chunk_size: 每个文本块的最大字符数
            chunk_overlap:  相邻块之间的重叠字符数（保证语义连贯）
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._text_splitter = None  # 懒加载
    
    @property
    def text_splitter(self):
        """获取文本分块器（懒加载，避免启动时导入 langchain）"""
        if self._text_splitter is None:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            # RecursiveCharacterTextSplitter 会尝试保持段落、句子完整
            self._text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                # 按优先级分割：先尝试大段分隔符，再尝试小段
                separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " "],
                length_function=len,  # 按字符数计算长度
            )
        return self._text_splitter
    
    def load_document(self, file_path: str):
        """
        加载文档（根据文件类型选择不同的加载器）
        
        Args:
            file_path: 文件绝对路径
            
        Returns:
            langchain Document 对象列表
            
        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 不支持的文件类型
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 根据扩展名选择加载器
        if file_path.endswith('.pdf'):
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(file_path)
        elif file_path.endswith('.docx'):
            from langchain_community.document_loaders import Docx2txtLoader
            loader = Docx2txtLoader(file_path)
        elif file_path.endswith('.txt'):
            from langchain_community.document_loaders import TextLoader
            loader = TextLoader(file_path, encoding='utf-8')
        else:
            raise ValueError(f"不支持的文件类型: {file_path}")
        
        return loader.load()
    
    def split_documents(self, documents) -> List:
        """
        将文档列表分割成更小的文本块
        
        Args:
            documents: Document 对象列表
            
        Returns:
            分割后的 Document 对象列表
        """
        return self.text_splitter.split_documents(documents)
    
    def process_document(self, file_path: str) -> List:
        """
        处理文档的完整流程：加载 + 分块
        
        Args:
            file_path: 文件路径
            
        Returns:
            文本块列表
        """
        # 1. 加载文档
        documents = self.load_document(file_path)
        
        # 2. 分割成小块
        chunks = self.split_documents(documents)
        
        # 3. 打印日志
        print(f"✓ 文档处理完成: {len(documents)} 页 → {len(chunks)} 个文本块")
        return chunks


# 全局单例，供 views 调用
document_service = DocumentService()