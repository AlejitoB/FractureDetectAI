FROM python:3.10-slim

WORKDIR /app

# instalar dependencias del sistema
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# copiar requirements primero para aprovechar cache
COPY requirements.txt .

# instalar dependencias de python
RUN pip install --no-cache-dir -r requirements.txt

# copiar el resto de archivos
COPY . .

# puerto que usa Hugging Face
EXPOSE 7860

# ejecutar la app
CMD ["python", "app_flask.py"]
