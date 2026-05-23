# Use the official Python 3.13 image since the pipeline was verified locally
FROM python:3.13-slim

# Set environment variables to keep Python behavior predictable
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system-level dependencies required for libsndfile and librosa
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project codebase into the container
COPY . .

# The project specifications state that infer.py must be provided to process the data [cite: 85]
CMD ["python", "infer.py"]