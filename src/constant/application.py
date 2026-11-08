import os

APP_HOST = os.getenv("APP_HOST", "0.0.0.0" if os.getenv("PORT") or os.getenv("RENDER") else "127.0.0.1")
APP_PORT = int(os.getenv("PORT", os.getenv("APP_PORT", 5000)))
