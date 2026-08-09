FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gdal-bin \
    libgdal-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir \
    torch==2.3.1 torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
    numpy scikit-image opencv-python-headless Pillow \
    rasterio pyproj shapely albumentations pandas h5py \
    fastapi uvicorn streamlit python-multipart \
    tqdm pyyaml python-dotenv matplotlib seaborn \
    onnx onnxruntime scipy lpips

# Copy project
COPY . .

# Create output directories
RUN mkdir -p data/outputs/api models/checkpoints

# Expose ports
EXPOSE 8000 8501

# Default: run Streamlit
CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]