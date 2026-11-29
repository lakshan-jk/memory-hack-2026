#!/bin/sh
# Runs once at docker build time with internet access.
# Downloads all-MiniLM-L6-v2 to /opt/models/minilm so it's available offline at runtime.
python3 -c "
from sentence_transformers import SentenceTransformer
import os
os.makedirs('/opt/models', exist_ok=True)
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
model.save('/opt/models/minilm')
print('[build] all-MiniLM-L6-v2 saved to /opt/models/minilm')
"
