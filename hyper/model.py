"""Load HYPER weights (safetensors) and run inference: embeddings and, optionally, a WESAD-trained stress score."""
import json
import os

import numpy as np
import torch

from .encoder import WristEncoder

DEFAULT_REPO = "HF_USERNAME/hyper"      # replaced with the published Hugging Face repo id
VARIANTS = {
    "finetuned": "hyper_finetuned.safetensors",     # pretrained + fine-tuned on all 15 WESAD people (with feature teacher)
    "ssl": "hyper_ssl.safetensors",                 # self-supervised only (PPG-DaLiA + BIG IDEAs), never saw WESAD
}


class Hyper:
    """HYPER encoder plus an optional linear stress head.

    >>> m = Hyper.from_pretrained()                       # downloads from the Hugging Face Hub
    >>> z = m.embed(eda, bvp, acc)                        # [N, 256] embeddings, one per 60 s window
    >>> p = m.stress_probability(eda, bvp, acc)           # [N] P(stress), WESAD-trained head
    """

    def __init__(self, encoder, head=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = encoder.to(self.device).eval()
        self.head = head          # dict: mean [256], scale [256], coef [256], intercept []

    @classmethod
    def from_pretrained(cls, repo_id=DEFAULT_REPO, variant="finetuned", local_dir=None, device=None):
        from safetensors.torch import load_file
        if local_dir is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo_id, VARIANTS[variant])
            try:
                head_path = hf_hub_download(repo_id, "stress_head.safetensors")
            except Exception:
                head_path = None
        else:
            path = os.path.join(local_dir, VARIANTS[variant])
            head_path = os.path.join(local_dir, "stress_head.safetensors")
            head_path = head_path if os.path.exists(head_path) else None
        enc = WristEncoder()
        enc.load_state_dict(load_file(path))
        head = None
        if head_path and variant == "finetuned":      # the head was fitted on the fine-tuned encoder's embeddings
            head = {k: v.numpy() for k, v in load_file(head_path).items()}
        return cls(enc, head, device)

    @torch.no_grad()
    def embed_windows(self, eda_w, bvp_w, acc_w, batch_size=256):
        """Embed preprocessed windows (see hyper.preprocess.windows). Returns [N, 256] numpy."""
        out = []
        for i in range(0, len(eda_w), batch_size):
            t = lambda x: torch.as_tensor(x[i:i + batch_size], dtype=torch.float32, device=self.device)
            out.append(self.encoder(t(eda_w), t(bvp_w), t(acc_w)).cpu().numpy())
        return np.concatenate(out)

    def embed(self, eda, bvp, acc, eda_ref=None, step_s=30.0):
        """Raw signals -> embeddings. eda_ref defaults to the median EDA of the first 5 min (use a calm recording if you have one)."""
        from .preprocess import windows
        if eda_ref is None:
            eda_ref = float(np.median(np.asarray(eda)[: 4 * 300]))
        e, b, a, self.last_t0s = windows(eda, bvp, acc, eda_ref, step_s)
        return self.embed_windows(e, b, a)

    def stress_probability(self, eda, bvp, acc, eda_ref=None, step_s=30.0):
        if self.head is None:
            raise RuntimeError("no stress head loaded (it ships with variant='finetuned')")
        z = self.embed(eda, bvp, acc, eda_ref, step_s)
        h = self.head
        logit = ((z - h["mean"]) / h["scale"]) @ h["coef"] + h["intercept"]
        return 1.0 / (1.0 + np.exp(-logit))
