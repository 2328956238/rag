# 文档解析服务：把PDF/Word/TXT转成文本
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from app.config import settings
import os


class DocumentService:
    """文档解析服务"""
    
    def __init__(self):
        # 文本分块器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            # 按段落、句子、字符优先级拆分
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " "],
            length_function=len,
        )
    
    def load_document(self, file_path: str) -> list[Document]:
        """
        根据文件类型加载文档
        支持: .pdf, .docx, .txt
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 根据扩展名选择加载器
        if file_path.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
        elif file_path.endswith('.docx'):
            loader = Docx2txtLoader(file_path)
        elif file_path.endswith('.txt'):
            loader = TextLoader(file_path, encoding='utf-8')
        else:
            raise ValueError(f"不支持的文件类型: {file_path}")
        
        # 加载并返回文档
        return loader.load()
    
    def split_documents(self, documents: list[Document]) -> list[Document]:
        """
        将文档拆分成小块
        每个小块约500字符，相邻块有50字符重叠
        """
        return self.text_splitter.split_documents(documents)
    
    def process_document(self, file_path: str) -> list[Document]:
        """
        完整流程：加载文档 -> 拆分文本
        """
        # 1. 加载文档
        documents = self.load_document(file_path)
        
        # 2. 拆分文本
        chunks = self.split_documents(documents)
        
        print(f"✓ 文档处理完成: {len(documents)}页 -> {len(chunks)}个文本块")
        return chunks


# 全局实例
document_service = DocumentService()