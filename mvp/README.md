# ITCloud AI 客服 MVP

这是一个可以独立启动的 AI 客服展示版，保留原项目最值得展示的能力：

- Vue 单页聊天界面
- FastAPI AI 客服接口
- MySQL 课程原数据
- Chroma 向量索引 + 关键词重排的 RAG
- Redis 会话历史、答案缓存和限流
- RabbitMQ 课程更新事件

项目不依赖原课堂系统的 Spring Boot 后端。课程数据由 `backend/app/seed.py` 初始化，修改课程时使用 `backend/scripts/update_course.py`，脚本会同时更新 MySQL 并发布 RabbitMQ 事件。

## 启动

1. 复制环境变量文件：

   ```powershell
   Copy-Item .env.example .env
   ```

2. 在 `.env` 中填写 `OPENAI_API_KEY`。没有 Key 也可以启动，服务会使用确定性的本地回答，便于检查 RAG、Redis 和 RabbitMQ 链路。

3. 启动：

   ```powershell
   docker compose up --build
   ```

4. 浏览器打开 <http://localhost:5173>。

首次启动会等待 MySQL、Redis 和 RabbitMQ 就绪，然后自动导入 30 条示例课程并建立 Chroma 索引。

## 演示 RabbitMQ 更新链路

另开一个终端运行：

```powershell
docker compose exec backend python scripts/update_course.py `
  --course-id 1 `
  --price 39 `
  --description "更新后的 Python 入门课程，增加项目实战章节"
```

脚本会：

1. 更新 MySQL；
2. 发布 `course.update` RabbitMQ 消息；
3. 后端消费者更新 Chroma 文档；
4. 清理 Redis 答案缓存。

下架课程：

```powershell
docker compose exec backend python scripts/update_course.py --course-id 1 --status archived
```

## 目录

```text
mvp/
├── backend/
│   ├── app/
│   │   ├── main.py          # API、RAG、Redis、MQ 启动入口
│   │   ├── rag.py           # Chroma + 关键词重排
│   │   ├── llm.py           # OpenAI 兼容模型与本地回退
│   │   ├── mq.py            # RabbitMQ 消费者
│   │   └── seed.py          # MySQL 初始化和示例课程
│   └── scripts/
│       └── update_course.py # MySQL + RabbitMQ 演示脚本
├── frontend/
│   └── src/App.vue          # 唯一页面
└── docker-compose.yml
```

## 设计边界

课程的预算、难度和分类是后端硬过滤条件。没有符合条件的课程时，接口返回空课程列表，不会悄悄放宽价格限制。答案缓存按会话隔离，追问不会复用其他会话的回答。RabbitMQ 消费采用手动确认和有限重试，失败消息进入死信队列。
