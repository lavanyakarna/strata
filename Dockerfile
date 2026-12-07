FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

# 1. CPU-only torch, before requirements.txt so requirements edits don't re-download it.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Remaining dependencies. torch is already satisfied, so pip won't pull the CUDA wheel.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 3. Bake both models into the image (separate layers, so changing one doesn't re-download the other).
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
RUN python -c "from model2vec import StaticModel; StaticModel.from_pretrained('minishlab/potion-base-8M')"

# 4. App code and data last, so edits only invalidate this layer.
COPY . .

# Both models are now cached, so fail fast instead of silently trying the network.
ENV HF_HUB_OFFLINE=1

EXPOSE 7860

# Shell form is needed for ${PORT:-7860} to expand; exec keeps uvicorn as PID 1
# so it receives SIGTERM directly.
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]