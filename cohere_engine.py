"""Cohere Transcribe 2.0 nano ASR engine (ONNX int8, CPU).

Drop-in replacement for faster-whisper in scanner.py. Uses the three graphs
exported from CohereLabs/cohere-transcribe-2.0-nano:

    features.onnx            waveform f32 [1, samples]        -> input_features, attention_mask
    encoder_int8.onnx        input_features, attention_mask   -> encoder_hidden, encoder_mask
    decoder_cached_int8.onnx input_ids [1,1] + past_k/v       -> logits, new_k*, new_v*

Prompt is six decoder ids: [13764, 7, 4, 5, <mode>, <language>].
Mode: clean=222, verbatim=221. Language: en=62, de=76, ... (see PROMPT_IDS).

The graph files + tokenizer.json live in MODEL_DIR (bind-mounted on the host).
"""
from __future__ import annotations

import os
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_DIR = os.environ.get("COHERE_MODEL_DIR", "/app/models")

PREFIX = [13764, 7, 4, 5]
MODE = {"clean": 222, "verbatim": 221}
LANG = {"ar": 28, "de": 76, "el": 77, "en": 62, "es": 169, "fr": 69, "it": 97,
        "ja": 98, "ko": 110, "nl": 60, "pl": 148, "pt": 149, "vi": 194, "zh": 50}

EOS = 3
LAYERS = 4
KV_HEADS = 4
HEAD_DIM = 128
MAX_STEPS = 512

# Mean per-token logprob -> 0..100 confidence. Calibrated so a clean line lands
# in the 80s-90s and a garbled one falls into the 30s-50s. There is no
# no-speech head in this model, so a short burst can still score high; the gate
# on scanner.py drops lines below MIN_CONF.
CONF_SCALE = 100.0
MIN_CONF = 35.0


class CohereEngine:
    def __init__(self, threads: int = None, mode: str = "clean", language: str = "en",
                 model_dir: str | None = None):
        d = model_dir or MODEL_DIR
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or int(os.environ.get("COHERE_THREADS", "4"))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]

        def load(name):
            path = os.path.join(d, name)
            if not os.path.exists(path):
                raise SystemExit(f"missing Cohere model file: {path}")
            return ort.InferenceSession(path, opts, providers=prov)

        self.fe = load("features.onnx")
        self.enc = load("encoder_int8.onnx")
        self.dec = load("decoder_cached_int8.onnx")
        self.tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        self.prompt = PREFIX + [MODE[mode], LANG.get(language, 62)]

    def transcribe(self, pcm: bytes) -> tuple[str, float]:
        """pcm: raw 16 kHz mono int16 bytes. Returns (text, confidence 0-100)."""
        if len(pcm) < 16000 * 2 * 0.25:  # < 250 ms
            return "", 0.0
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

        feats, mask = self.fe.run(None, {"waveform": audio[None, :]})
        mask = mask.astype(np.int64)
        hidden, enc_mask = self.enc.run(
            None, {"input_features": feats, "attention_mask": mask})
        enc_mask = enc_mask.astype(np.int64)

        keys = [np.zeros((1, KV_HEADS, 0, HEAD_DIM), np.float32) for _ in range(LAYERS)]
        vals = [np.zeros((1, KV_HEADS, 0, HEAD_DIM), np.float32) for _ in range(LAYERS)]

        seq = list(self.prompt)
        gen: list[int] = []
        logprobs: list[float] = []
        idx = 0
        steps = 0
        while steps < MAX_STEPS:
            feed = {
                "input_ids": np.array([[seq[idx]]], dtype=np.int64),
                "encoder_hidden": hidden,
                "encoder_mask": enc_mask,
            }
            for layer in range(LAYERS):
                feed[f"past_k{layer}"] = keys[layer]
                feed[f"past_v{layer}"] = vals[layer]
            out = self.dec.run(None, feed)
            logits = out[0][0, -1].astype(np.float32)
            keys = [out[1 + layer * 2] for layer in range(LAYERS)]
            vals = [out[2 + layer * 2] for layer in range(LAYERS)]
            steps += 1
            idx += 1
            if idx < len(seq):
                continue
            nxt = int(np.argmax(logits))
            if nxt == EOS:
                break
            # logprob of the chosen token = logit - logsumexp(logits)
            m = logits.max()
            lse = m + float(np.log(np.exp(logits - m).sum()))
            logprobs.append(float(logits[nxt]) - lse)
            gen.append(nxt)
            seq.append(nxt)

        text = self.tok.decode(gen, skip_special_tokens=True).strip()
        if not logprobs:
            return "", 0.0
        avg_lp = sum(logprobs) / len(logprobs)
        conf = max(0.0, min(100.0, CONF_SCALE * (1.0 + avg_lp)))
        return text, conf
