"""Load pinned Gemma adapters and select one per tutor request."""
import json
from pathlib import Path
from threading import Lock

from .baseline import checksum


def locate_trained_adapter(artifact, mount=Path("/kaggle/input")):
    owner, slug = artifact["dataset"].split("/")
    paths = (mount / slug, mount / "datasets" / owner / slug)
    matched = {path.resolve() for path in paths
               if (path / "adapter_config.json").is_file()
               and (path / "adapter_model.safetensors").is_file()
               and checksum(path / "adapter_model.safetensors") == artifact["weights_sha256"]
               and checksum(path / "adapter_config.json") == artifact["config_sha256"]}
    if len(matched) != 1:
        raise ValueError("Expected exactly one mounted training adapter matching both checksums")
    return matched.pop()


class TaskAdapters:
    def __init__(self, generator, original, trained):
        self.generator = generator
        self.original = original
        self.trained = trained
        self.lock = Lock()

    def __call__(self, messages):
        task = json.loads(messages[-1]["content"])["tasks"]
        name = "correction" if "correct" in task else "original"
        with self.lock:
            if self.generator.model is None:
                from peft import PeftModel

                self.generator.load()
                self.generator.model = PeftModel.from_pretrained(
                    self.generator.model, self.original, adapter_name="original", is_trainable=False
                )
                self.generator.model.load_adapter(self.trained, adapter_name="correction", is_trainable=False)
                self.generator.model.eval()
            self.generator.model.set_adapter(name)
            return self.generator(messages)
