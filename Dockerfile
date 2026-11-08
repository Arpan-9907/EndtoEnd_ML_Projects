FROM python:3.8.5-slim-buster

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir -r requirements.txt

ENV APP_HOST=0.0.0.0

EXPOSE 5000

CMD ["python3", "app.py"]
