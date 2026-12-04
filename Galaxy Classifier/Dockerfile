# slim Debian-based Python to keep the image smaller than the full image
FROM python:3.11-slim

# set the working directory inside the container
WORKDIR /app

# install CPU-only PyTorch from the official PyTorch index (avoids the 2.5 GB CUDA wheels)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# install the remaining dependencies
RUN pip install --no-cache-dir pillow numpy matplotlib gradio

# copy the app and the one weights file the app actually loads
COPY app.py .
COPY checkpoints/resnet18_finetuned.pth .

# tell Docker this container uses port 7860
EXPOSE 7860

# run the app
CMD ["python", "app.py"]