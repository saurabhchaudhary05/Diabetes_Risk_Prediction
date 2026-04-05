FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Download dataset on build
RUN python -c "from src.data_processor import DataProcessor; DataProcessor().load_data()"

# Expose ports for Streamlit and FastAPI
EXPOSE 8501 8000

# Default: run Streamlit UI
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
