import time
from typing import Iterable

import pymysql

from .config import MYSQL


COURSES = [
    ("Python 编程入门", "data", "beginner", 99, "从变量、函数到文件处理，适合第一次学习 Python 的同学。"),
    ("Python 数据分析实战", "data", "intermediate", 159, "使用 pandas 和可视化完成真实数据分析项目。"),
    ("Java 后端开发基础", "backend", "beginner", 129, "学习 Java 语法、面向对象和常用集合。"),
    ("Spring Boot 企业级开发", "backend", "intermediate", 199, "构建 REST API、数据库访问和基础鉴权服务。"),
    ("Vue 3 前端开发", "frontend", "beginner", 139, "从组件、响应式数据到路由，完成一个 Vue 应用。"),
    ("React 工程化实践", "frontend", "intermediate", 229, "掌握 React Hooks、状态管理和前端工程化。"),
    ("TypeScript 从入门到项目", "frontend", "beginner", 119, "用 TypeScript 提升 JavaScript 项目的可维护性。"),
    ("MySQL 数据库基础", "data", "beginner", 79, "学习表设计、查询、索引和事务。"),
    ("Redis 实战", "backend", "intermediate", 149, "缓存、分布式锁、限流与常见 Redis 数据结构。"),
    ("RabbitMQ 消息队列", "backend", "intermediate", 169, "交换机、队列、确认机制和可靠消息投递。"),
    ("Docker 容器化入门", "devops", "beginner", 89, "使用 Dockerfile 和 Compose 部署常见应用。"),
    ("Kubernetes 基础", "devops", "advanced", 249, "理解 Pod、Service、Deployment 和基础运维。"),
    ("Linux 服务器运维", "devops", "beginner", 109, "掌握常用命令、权限、日志和服务管理。"),
    ("Git 团队协作", "devops", "beginner", 49, "分支、合并、冲突处理和团队协作工作流。"),
    ("机器学习基础", "data", "intermediate", 219, "从特征工程到模型评估，完成入门级机器学习项目。"),
    ("深度学习入门", "data", "advanced", 299, "神经网络、训练流程和常见深度学习模型。"),
    ("HTML 与 CSS 页面设计", "frontend", "beginner", 59, "完成响应式页面、布局和基础视觉样式。"),
    ("Node.js 服务端开发", "backend", "intermediate", 179, "使用 Node.js 构建 API 和后台服务。"),
    ("Go 语言基础", "backend", "beginner", 129, "学习 Go 语法、并发和 HTTP 服务开发。"),
    ("算法与数据结构", "backend", "intermediate", 189, "数组、链表、树、图和常见算法思想。"),
    ("Python 自动化办公", "data", "beginner", 69, "使用 Python 完成文件、表格和批量任务自动化。"),
    ("SQL 查询进阶", "data", "intermediate", 139, "窗口函数、复杂连接和查询性能优化。"),
    ("前端性能优化", "frontend", "advanced", 239, "从网络、渲染到资源加载优化页面性能。"),
    ("API 设计实战", "backend", "intermediate", 159, "设计清晰、稳定、可演进的 HTTP API。"),
    ("CI/CD 持续交付", "devops", "intermediate", 199, "用流水线自动完成测试、构建和部署。"),
    ("数据可视化入门", "data", "beginner", 99, "使用图表讲清楚数据，完成可视化展示。"),
    ("Nginx 网关配置", "devops", "intermediate", 109, "反向代理、静态资源、HTTPS 和基础限流。"),
    ("Prompt 工程与应用", "data", "beginner", 89, "学习如何设计稳定的模型提示词和应用流程。"),
    ("RAG 应用开发", "data", "advanced", 259, "向量检索、重排、上下文拼接和问答应用。"),
    ("软件测试入门", "backend", "beginner", 79, "单元测试、接口测试和常见质量保障方法。"),
]


def connect():
    settings = dict(MYSQL)
    settings.pop("cursorclass", None)
    return pymysql.connect(**settings)


def init_database(retries: int = 30) -> None:
    last_error = None
    for _ in range(retries):
        try:
            with connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS courses (
                            id BIGINT PRIMARY KEY,
                            title VARCHAR(255) NOT NULL,
                            category VARCHAR(32) NOT NULL,
                            level VARCHAR(32) NOT NULL,
                            price DECIMAL(10, 2) NOT NULL,
                            description TEXT NOT NULL,
                            status VARCHAR(32) NOT NULL DEFAULT 'published',
                            updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                                ON UPDATE CURRENT_TIMESTAMP,
                            INDEX idx_course_filters (status, category, level, price)
                        ) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci
                        """
                    )
                    cur.execute("SELECT COUNT(*) FROM courses")
                    if cur.fetchone()[0] == 0:
                        cur.executemany(
                            """
                            INSERT INTO courses
                                (id, title, category, level, price, description, status)
                            VALUES (%s, %s, %s, %s, %s, %s, 'published')
                            """,
                            [
                                (i, title, category, level, price, description)
                                for i, (title, category, level, price, description)
                                in enumerate(COURSES, start=1)
                            ],
                        )
            return
        except Exception as exc:
            last_error = exc
            time.sleep(2)
    raise RuntimeError(f"MySQL 初始化失败: {last_error}") from last_error


def fetch_courses(status: str = "published") -> list[dict]:
    with connect() as conn:
        with conn.cursor(pymysql.cursors.DictCursor) as cur:
            cur.execute(
                """
                SELECT id, title, category, level, CAST(price AS FLOAT) AS price,
                       description, status
                FROM courses
                WHERE status = %s
                ORDER BY id
                """,
                (status,),
            )
            return list(cur.fetchall())


def get_course(course_id: int) -> dict | None:
    with connect() as conn:
        with conn.cursor(pymysql.cursors.DictCursor) as cur:
            cur.execute(
                """
                SELECT id, title, category, level, CAST(price AS FLOAT) AS price,
                       description, status
                FROM courses WHERE id = %s
                """,
                (course_id,),
            )
            return cur.fetchone()


def update_course(course_id: int, **changes) -> dict | None:
    allowed = {"title", "category", "level", "price", "description", "status"}
    fields = [(key, value) for key, value in changes.items() if key in allowed and value is not None]
    if not fields:
        return get_course(course_id)
    assignments = ", ".join(f"{key} = %s" for key, _ in fields)
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"UPDATE courses SET {assignments} WHERE id = %s",
                [value for _, value in fields] + [course_id],
            )
    return get_course(course_id)
