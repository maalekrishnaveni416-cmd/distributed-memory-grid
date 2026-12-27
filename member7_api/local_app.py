"""Run the API with the local Qwen inference backend."""

from member7_api.main import app
from member7_api.local_inference import LocalInferenceBackend


app.state.inference_backend = LocalInferenceBackend()