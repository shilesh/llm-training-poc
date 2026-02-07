FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU version and training libraries
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

# Install other ML libraries from PyPI
RUN pip install --no-cache-dir \
    transformers \
    datasets \
    peft \
    accelerate \
    trl \
    psutil

# Set working directory
WORKDIR /workspace

CMD ["/bin/bash"]