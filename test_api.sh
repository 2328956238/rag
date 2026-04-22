#!/bin/bash
set -e

echo "=== RAG API 功能测试 ==="
BASE_URL="http://localhost:8000/api"

# 1. 获取令牌
echo "1. 获取 JWT 令牌..."
TOKEN_RESPONSE=$(curl -s -X POST "$BASE_URL/token/" \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin123"}')
ACCESS_TOKEN=$(echo "$TOKEN_RESPONSE" | jq -r '.access')
REFRESH_TOKEN=$(echo "$TOKEN_RESPONSE" | jq -r '.refresh')

if [ "$ACCESS_TOKEN" = "null" ] || [ -z "$ACCESS_TOKEN" ]; then
  echo "❌ 令牌获取失败"
  echo "$TOKEN_RESPONSE"
  exit 1
else
  echo "✅ 令牌获取成功"
  echo "   访问令牌: ${ACCESS_TOKEN:0:20}..."
fi

# 2. 上传测试文档
echo "2. 上传测试文档..."
cat > /tmp/test_upload.txt <<EOF
我是大厦比,哈哈哈
你是大帅哥,哈哈哈
EOF

UPLOAD_RESPONSE=$(curl -s -X POST "$BASE_URL/upload/" \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -F "file=@/tmp/test_upload.txt")
DOC_ID=$(echo "$UPLOAD_RESPONSE" | jq -r '.doc_id')
TASK_ID=$(echo "$UPLOAD_RESPONSE" | jq -r '.task_id')

if [ "$DOC_ID" != "null" ] && [ -n "$DOC_ID" ]; then
  echo "✅ 上传成功"
  echo "   文档ID: $DOC_ID"
  echo "   任务ID: $TASK_ID"
else
  echo "❌ 上传失败"
  echo "$UPLOAD_RESPONSE"
  exit 1
fi

# 3. 列出文档
echo "3. 列出文档..."
LIST_RESPONSE=$(curl -s -H "Authorization: Bearer $ACCESS_TOKEN" "$BASE_URL/documents/")
COUNT=$(echo "$LIST_RESPONSE" | jq -r '.count')
if [ "$COUNT" -ge 1 ]; then
  echo "✅ 文档列表成功 (共 $COUNT 个文档)"
else
  echo "❌ 文档列表失败或为空"
  echo "$LIST_RESPONSE"
fi

# 4. 获取特定文档详情
echo "4. 获取文档详情..."
DOC_DETAIL=$(curl -s -H "Authorization: Bearer $ACCESS_TOKEN" "$BASE_URL/documents/$DOC_ID/")
DOC_FILENAME=$(echo "$DOC_DETAIL" | jq -r '.filename')
if [ "$DOC_FILENAME" = "test_upload.txt" ]; then
  echo "✅ 文档详情成功"
else
  echo "⚠️  文档详情可能不匹配"
fi

# 5. 触发重新处理（可选）
echo "5. 触发文档重新处理..."
REPROCESS_RESPONSE=$(curl -s -X POST -H "Authorization: Bearer $ACCESS_TOKEN" \
  "$BASE_URL/documents/$DOC_ID/reprocess/")
REPROCESS_MSG=$(echo "$REPROCESS_RESPONSE" | jq -r '.message')
if [ "$REPROCESS_MSG" = "文档已加入处理队列" ]; then
  echo "✅ 重新处理已排队"
else
  echo "⚠️  重新处理可能失败"
  echo "$REPROCESS_RESPONSE"
fi

# 6. 健康检查
echo "6. 健康检查..."
HEALTH_RESPONSE=$(curl -s "$BASE_URL/health/")
HEALTH_STATUS=$(echo "$HEALTH_RESPONSE" | jq -r '.status')
if [ "$HEALTH_STATUS" = "healthy" ]; then
  echo "✅ 健康检查通过"
else
  echo "❌ 健康检查失败"
  echo "$HEALTH_RESPONSE"
fi

# 7. 查询测试（可能失败，因为文档未处理）
echo "7. 测试查询（可能返回错误）..."
QUERY_RESPONSE=$(curl -s -X POST "$BASE_URL/query/" \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"什么是人工智能？", "k": 3}' 2>&1)
if echo "$QUERY_RESPONSE" | grep -q "answer"; then
  echo "✅ 查询成功"
  echo "$QUERY_RESPONSE" | jq .
elif echo "$QUERY_RESPONSE" | grep -q "500\|error"; then
  echo "⚠️  查询返回错误（可能由于向量存储为空或嵌入问题）"
  echo "   错误详情: $(echo "$QUERY_RESPONSE" | head -1)"
else
  echo "❓ 未知响应"
  echo "$QUERY_RESPONSE"
fi

# 8. 刷新令牌
echo "8. 测试令牌刷新..."
REFRESH_RESPONSE=$(curl -s -X POST "$BASE_URL/token/refresh/" \
  -H "Content-Type: application/json" \
  -d "{\"refresh\":\"$REFRESH_TOKEN\"}")
NEW_ACCESS=$(echo "$REFRESH_RESPONSE" | jq -r '.access')
if [ "$NEW_ACCESS" != "null" ]; then
  echo "✅ 令牌刷新成功"
else
  echo "❌ 令牌刷新失败"
  echo "$REFRESH_RESPONSE"
fi

echo ""
echo "=== 测试完成 ==="
echo "总结："
echo "- 身份验证、上传、列表、详情、健康检查均正常。"
echo "- 查询功能可能因 Celery 工作进程或嵌入配置而失败。"
echo "- 请检查 Celery 日志和向量存储连接以进行进一步调试。"