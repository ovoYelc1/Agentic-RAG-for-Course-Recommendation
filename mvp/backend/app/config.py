import os


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


MYSQL = {
    "host": env("MYSQL_HOST", "localhost"),
    "port": int(env("MYSQL_PORT", "3306")),
    "user": env("MYSQL_USER", "itcloud"),
    "password": env("MYSQL_PASSWORD", "itcloud"),
    "database": env("MYSQL_DATABASE", "itcloud_mvp"),
    "charset": "utf8mb4",
    "cursorclass": None,
    "autocommit": True,
}

REDIS_URL = f"redis://{env('REDIS_HOST', 'localhost')}:{env('REDIS_PORT', '6379')}/0"
RABBITMQ_URL = (
    f"amqp://{env('RABBITMQ_USER', 'itcloud')}:{env('RABBITMQ_PASSWORD', 'itcloud')}"
    f"@{env('RABBITMQ_HOST', 'localhost')}:{env('RABBITMQ_PORT', '5672')}/"
)
CHROMA_PATH = env("CHROMA_PATH", "./data/chroma")
DEMO_ACCESS_KEY = env("DEMO_ACCESS_KEY", "")
