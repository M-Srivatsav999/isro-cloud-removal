FROM python:3.11-slim

WORKDIR /app

# Install geospatial & OpenCV system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin \
    libgdal-dev \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch first for smaller image
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .

# Install remaining Python dependencies
RUN pip install --no-cache-dir \
    numpy scikit-image opencv-python-headless Pillow \
    rasterio pyproj shapely albumentations pandas h5py \
    fastapi uvicorn streamlit python-multipart \
    tqdm pyyaml python-dotenv matplotlib seaborn \
    onnx onnxruntime scipy lpips

COPY . .

RUN mkdir -p data/outputs/api models/checkpoints

EXPOSE 8000 8501

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
