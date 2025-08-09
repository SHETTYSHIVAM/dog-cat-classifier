FROM tensorflow/tensorflow:2.15.0-gpu

# Set working directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Configure Kaggle credentials
COPY kaggle.json /root/.kaggle/kaggle.json
RUN chmod 600 /root/.kaggle/kaggle.json

# Copy backend code
COPY dog-cat-backend /app/dog-cat-backend

WORKDIR /app/dog-cat-backend

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]