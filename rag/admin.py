from django.contrib import admin
from .models import Document, DocumentChunk, ChatHistory


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ('filename', 'user', 'status', 'uploaded_at', 'chunk_count')
    list_filter = ('status', 'uploaded_at')
    search_fields = ('filename', 'user__username')
    readonly_fields = ('id', 'uploaded_at', 'processed_at')
    fieldsets = (
        ('基本信息', {
            'fields': ('id', 'user', 'filename', 'file_path', 'file_size', 'mime_type')
        }),
        ('处理状态', {
            'fields': ('status', 'chunk_count', 'uploaded_at', 'processed_at')
        }),
    )


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = ('document', 'chunk_index', 'created_at')
    list_filter = ('document',)
    search_fields = ('document__filename', 'chunk_text')
    readonly_fields = ('id', 'created_at')


@admin.register(ChatHistory)
class ChatHistoryAdmin(admin.ModelAdmin):
    list_display = ('user', 'query_preview', 'created_at')
    list_filter = ('created_at', 'user')
    search_fields = ('query', 'response', 'user__username')
    readonly_fields = ('id', 'created_at')
    
    def query_preview(self, obj):
        return obj.query[:50] + '...' if len(obj.query) > 50 else obj.query
    query_preview.short_description = '查询'
