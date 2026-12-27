"""Pinned, local-only CPU sentence embeddings for topical grouping."""

from hashlib import file_digest

MODEL_REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
MODEL_FILES = {
    "model_quint8_avx2.onnx": (
        118453870, "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f",
    ),
    "tokenizer.json": (9081518, "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"),
}
MAX_TOKENS = 128
EMBEDDING_DIM = 384


def mean_pool_normalize(hidden, mask):
    import numpy as np

    mask = mask[:, :, None]
    pooled = np.where(mask, hidden, 0).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
    return (pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)).astype(np.float32)


class MiniLM:
    def __init__(self, directory):
        files = {}
        for name, (size, digest) in MODEL_FILES.items():
            path = directory / name
            if not path.is_file():
                raise ValueError(f"missing pinned MiniLM asset {path}; stage local model files or pass --model-dir")
            with path.open("rb") as src:
                if path.stat().st_size != size or file_digest(src, "sha256").hexdigest() != digest:
                    raise ValueError(f"pinned MiniLM asset failed size/SHA-256 verification: {path}")
            files[name] = path
        try:
            import numpy as np
            import onnxruntime as ort
            import tokenizers
        except ImportError as exc:
            raise ImportError("topical bundling requires the pairwise-topical extra (NumPy, ONNX Runtime, tokenizers)") from exc

        self.np = np
        try:
            self.tokenizer = tokenizers.Tokenizer.from_file(str(files["tokenizer.json"]))
            pad_id = self.tokenizer.token_to_id("<pad>")
            if pad_id is None:
                raise ValueError("missing pad token")
            self.tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
            self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(files["model_quint8_avx2.onnx"]), sess_options=options, providers=["CPUExecutionProvider"],
            )
            self.inputs = {value.name for value in self.session.get_inputs()}
            if not {"input_ids", "attention_mask"} <= self.inputs <= {"input_ids", "attention_mask", "token_type_ids"}:
                raise ValueError(f"unexpected MiniLM inputs: {sorted(self.inputs)}")
        except Exception as exc:
            raise ValueError(f"could not initialize pinned MiniLM CPU runtime: {exc}") from exc
        self.metadata = {
            "repo": MODEL_REPO, "revision": MODEL_REVISION, "provider": "CPUExecutionProvider",
            "max_tokens": MAX_TOKENS, "pooling": "attention_mask_mean_then_l2",
            "runtime_versions": {"onnxruntime": ort.__version__, "tokenizers": tokenizers.__version__, "numpy": np.__version__},
            "files": {
                name: {"bytes": size, "sha256": digest, "upstream_path": f"onnx/{name}" if name.endswith(".onnx") else name}
                for name, (size, digest) in MODEL_FILES.items()
            },
        }

    def embed(self, texts):
        try:
            encodings = self.tokenizer.encode_batch(texts)
            feeds = {
                name: self.np.asarray([getattr(value, attr) for value in encodings], dtype=self.np.int64)
                for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"), ("token_type_ids", "type_ids"))
                if name in self.inputs
            }
            hidden, = self.session.run(["last_hidden_state"], feeds)
            if hidden.shape != (*feeds["attention_mask"].shape, EMBEDDING_DIM):
                raise ValueError(f"unexpected MiniLM output shape: {hidden.shape}")
            return mean_pool_normalize(hidden, feeds["attention_mask"])
        except Exception as exc:
            raise ValueError(f"pinned MiniLM CPU inference failed: {exc}") from exc
