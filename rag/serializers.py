"""
DRF序列化器用于输入验证
"""
from rest_framework import serializers
from django.contrib.auth.models import User
from .models import Document, DocumentChunk, ChatHistory


class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ['id', 'username', 'email', 'first_name', 'last_name']
        read_only_fields = ['id']


class DocumentSerializer(serializers.ModelSerializer):
    user = UserSerializer(read_only=True)
    user_id = serializers.IntegerField(write_only=True, required=False)
    
    class Meta:
        model = Document
        fields = [
            'id', 'user', 'user_id', 'filename', 'file_path', 
            'file_size', 'mime_type', 'chunk_count', 'status',
            'uploaded_at', 'processed_at'
        ]
        read_only_fields = ['id', 'uploaded_at', 'processed_at', 'chunk_count']
    
    def validate_file_size(self, value):
        """验证文件大小"""
        max_size = 100 * 1024 * 1024  # 100MB
        if value > max_size:
            raise serializers.ValidationError(f"文件大小不能超过 {max_size // (1024*1024)}MB")
        return value
    
    def validate_filename(self, value):
        """验证文件名"""
        if not value:
            raise serializers.ValidationError("文件名不能为空")
        # 防止路径遍历
        if '..' in value or '/' in value or '\\' in value:
            raise serializers.ValidationError("文件名包含非法字符")
        return value


class DocumentChunkSerializer(serializers.ModelSerializer):
    class Meta:
        model = DocumentChunk
        fields = ['id', 'document', 'chunk_index', 'chunk_text', 'vector_id', 'metadata', 'created_at']
        read_only_fields = ['id', 'created_at']


class ChatHistorySerializer(serializers.ModelSerializer):
    user = UserSerializer(read_only=True)
    user_id = serializers.IntegerField(write_only=True, required=False)
    documents = DocumentSerializer(many=True, read_only=True)
    document_ids = serializers.ListField(
        child=serializers.UUIDField(),
        write_only=True,
        required=False
    )
    
    class Meta:
        model = ChatHistory
        fields = [
            'id', 'user', 'user_id', 'query', 'response',
            'documents', 'document_ids', 'created_at'
        ]
        read_only_fields = ['id', 'created_at']
    
    def validate_query(self, value):
        """验证查询内容"""
        if not value or len(value.strip()) == 0:
            raise serializers.ValidationError("查询内容不能为空")
        if len(value) > 10000:
            raise serializers.ValidationError("查询内容过长")
        return value.strip()
    
    def create(self, validated_data):
        """创建聊天记录并关联文档"""
        document_ids = validated_data.pop('document_ids', [])
        user_id = validated_data.pop('user_id', None)
        
        if user_id:
            validated_data['user_id'] = user_id
        
        instance = super().create(validated_data)
        
        # 关联文档
        if document_ids:
            documents = Document.objects.filter(id__in=document_ids)
            instance.documents_used.set(documents)
        
        return instance


class UploadDocumentSerializer(serializers.Serializer):
    """上传文档序列化器"""
    file = serializers.FileField(
        max_length=255,
        allow_empty_file=False,
        help_text="支持PDF、DOCX、TXT格式"
    )
    user_id = serializers.IntegerField(required=False)
    
    def validate_file(self, value):
        """验证文件类型"""
        allowed_extensions = ['.pdf', '.docx', '.txt']
        import os
        ext = os.path.splitext(value.name)[-1].lower()
        if ext not in allowed_extensions:
            raise serializers.ValidationError(
                f"不支持的文件类型，仅支持: {', '.join(allowed_extensions)}"
            )
        return value


class QuerySerializer(serializers.Serializer):
    """查询序列化器"""
    query = serializers.CharField(
        max_length=1000,
        min_length=1,
        help_text="用户查询问题"
    )
    k = serializers.IntegerField(
        default=3,
        min_value=1,
        max_value=20,
        help_text="返回最相关的k个文档块"
    )
    doc_ids = serializers.ListField(
        child=serializers.UUIDField(),
        required=False,
        help_text="限制在特定文档中搜索"
    )
    user_id = serializers.IntegerField(required=False)
# 新增增强 RAG 查询参数
    use_enhanced = serializers.BooleanField(
        default=True,
        required=False,
        help_text="是否使用增强版RAG（含追踪/改写/缓存）"
    )
    use_cache = serializers.BooleanField(
        default=True,
        required=False,
        help_text="是否使用缓存"
    )
    use_rewrite = serializers.BooleanField(
        default=True,
        required=False,
        help_text="是否使用Query改写"
    )
    use_mmr = serializers.BooleanField(
        default=False,
        required=False,
        help_text="是否使用MMR混合检索"
    )