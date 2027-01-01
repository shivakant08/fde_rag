import json
import time
import urllib.request
import urllib.error
from typing import Any

from fde_rag.config import OllamaConfig

class OllamaError(RuntimeError):
    """Raised when Ollama fails after bounded retries or returns invalid payloads."""

class OllamaClient:
    def __init__(self, config:OllamaConfig)->None:
        self.config = config

    def _post_json(self, path: str, payload: dict[str, Any])->dict[str, Any]:
        url = f"{self.config.base_url.rstrip('/')}{path}"
        body = json.dumps(payload).encode("utf-8")
        timeout = self.config.connect_timeout_s + self.config.read_timeout_s

        last_exec: Exception | None = None
        for attempt in range(self.config.max_retries +1):
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as res:
                    raw = res.read().decode("utf-8")
                    return json.loads(raw)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_exec= exc
                if attempt == self.config.max_retries:
                    break
                time.sleep(0.25 * (2**attempt))
        raise OllamaError(f"Ollama request to {path} failed: {last_exec}") from last_exec


    def embed(self, text: str, model: str | None = None)-> list[float]:
        target_model = model | self.config.embed_model
        data = self._post_json(
            "/api/embeddings",
            {
                "model": target_model,
                "prompt": text,
                "keep_alive": self.config.keep_alive,
            },
        )

        embedding = data.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise OllamaError(f"Invalid embedding response from model={target_model}!r")
        return [float(x) for x in embedding]

            