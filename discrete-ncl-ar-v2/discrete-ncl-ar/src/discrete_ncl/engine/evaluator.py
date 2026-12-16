from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision

from discrete_ncl.config import ExperimentConfig
from discrete_ncl.models import DiscreteCausalAR, DiscreteTokenizerWrapper


def compute_fid_or_fallback(real_dir: str | Path, gen_dir: str | Path) -> Tuple[float, str]:
    """
    Compute Clean-FID if `cleanfid` is installed, otherwise compute a deterministic
    diagonal-Gaussian Fréchet feature distance fallback over RGB pixels.
    """
    try:
        from cleanfid import fid
        score = fid.compute_fid(str(real_dir), str(gen_dir), mode="clean", num_workers=0, verbose=False)
        return float(score), "Clean-FID"
    except Exception:
        def folder_stats(folder: str | Path):
            files = sorted([f for f in os.listdir(folder) if f.endswith(".png")])
            arrs = []
            for fn in files:
                im = Image.open(os.path.join(folder, fn)).convert("RGB").resize((64, 64))
                arrs.append(np.asarray(im, dtype=np.float32).reshape(-1) / 255.0)
            x = np.stack(arrs, axis=0)
            return x.mean(axis=0), x.var(axis=0) + 1e-6

        mu1, v1 = folder_stats(real_dir)
        mu2, v2 = folder_stats(gen_dir)
        dist = float(np.sum((mu1 - mu2) ** 2) + np.sum(v1 + v2 - 2.0 * np.sqrt(v1 * v2)))
        return dist, "Approx-FD (fallback)"


class AREvaluator:
    """
    Multi-metric evaluator for discrete autoregressive visual generation:
      - Teacher-forced Cross-Entropy Loss & Token Perplexity
      - Rollout Cross-Entropy Loss & Exposure Gap (Rollout NLL - TF NLL)
      - Step-by-step Rollout Drift curve & Mean/Final Drift
      - Rollout Top-1 and Top-5 Accuracy
      - Generation Throughput (tokens/sec) & Latency (ms/sample)
      - Clean-FID (with deterministic Approx-FD fallback)
    """
    def __init__(
        self,
        cfg: ExperimentConfig,
        tokenizer: DiscreteTokenizerWrapper,
        device: torch.device,
        use_cuda: bool,
    ):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.device = device
        self.use_cuda = use_cuda
        self.vocab_size = tokenizer.vocab_size
        self.criterion = nn.CrossEntropyLoss()

    @torch.no_grad()
    def evaluate(
        self,
        model: DiscreteCausalAR,
        eval_loader: DataLoader,
        real_dir: str | Path,
        gen_dir: str | Path,
        noise_level: float,
        strategy: str = "uniform",
    ) -> Tuple[Dict[str, float], np.ndarray]:
        model.eval()
        prompt_len = self.cfg.evaluation.prompt_len
        seq_len = self.cfg.data.seq_len
        num_batches = self.cfg.evaluation.num_eval_batches

        tf_losses = []
        rollout_nlls = []
        drift_curves = []
        top1_accs = []
        top5_accs = []
        total_new_tokens = 0
        total_gen_time = 0.0
        total_eval_items = 0

        for b_idx, (toks,) in enumerate(eval_loader):
            if b_idx >= num_batches:
                break
            toks = toks.to(self.device)
            inp, tgt = toks[:, :-1], toks[:, 1:]
            logits_tf = model(inp, noise_level=0.0)
            tf_losses.append(float(self.criterion(logits_tf.reshape(-1, self.vocab_size), tgt.reshape(-1)).item()))

            prompt = toks[:, :prompt_len]
            gt_cont = toks[:, prompt_len:]

            if self.use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_full, step_logits = model.generate_rollout(
                prompt,
                target_len=seq_len,
                temperature=self.cfg.evaluation.temperature,
                top_k=self.cfg.evaluation.top_k,
                top_p=self.cfg.evaluation.top_p,
            )
            if self.use_cuda:
                torch.cuda.synchronize()
            total_gen_time += (time.perf_counter() - t0)
            total_new_tokens += prompt.size(0) * (seq_len - prompt_len)
            total_eval_items += prompt.size(0)

            assert step_logits is not None
            rollout_nll = self.criterion(step_logits.reshape(-1, self.vocab_size), gt_cont.reshape(-1))
            rollout_nlls.append(float(rollout_nll.item()))

            gen_cont = gen_full[:, prompt_len:]
            step_mismatch = (gen_cont != gt_cont).float().mean(dim=0).cpu().numpy()
            drift_curves.append(step_mismatch)

            top1 = torch.argmax(step_logits, dim=-1)
            top1_accs.append(float((top1 == gt_cont).float().mean().item()))

            k5 = min(5, self.vocab_size)
            top5 = torch.topk(step_logits, k=k5, dim=-1).indices
            top5_accs.append(float((top5 == gt_cont.unsqueeze(-1)).any(dim=-1).float().mean().item()))

        # Generate and save visual samples
        gen_path = Path(gen_dir)
        gen_path.mkdir(parents=True, exist_ok=True)
        saved = 0
        target_n = self.cfg.evaluation.num_gen_samples
        for (toks,) in eval_loader:
            toks = toks.to(self.device)
            batch_n = min(toks.size(0), target_n - saved)
            if batch_n <= 0:
                break
            prompt = toks[:batch_n, :prompt_len]
            gen_toks, _ = model.generate_rollout(
                prompt,
                target_len=seq_len,
                temperature=self.cfg.evaluation.temperature,
                top_k=self.cfg.evaluation.top_k,
                top_p=self.cfg.evaluation.top_p,
            )
            imgs = self.tokenizer.decode_from_tokens(gen_toks)
            for i in range(imgs.size(0)):
                torchvision.utils.save_image(imgs[i], str(gen_path / f"gen_{saved:04d}.png"))
                saved += 1
                if saved >= target_n:
                    break

        fd_score, fd_name = compute_fid_or_fallback(real_dir, gen_path)

        avg_tf = float(np.mean(tf_losses))
        avg_rollout_nll = float(np.mean(rollout_nlls))
        mean_drift_curve = np.mean(np.stack(drift_curves, axis=0), axis=0)
        tps = float(total_new_tokens / max(total_gen_time, 1e-6))
        ms_per_item = float((total_gen_time / max(total_eval_items, 1)) * 1000.0)

        metrics = {
            "noise_level": float(noise_level),
            "strategy": strategy,
            "tf_loss": avg_tf,
            "perplexity": float(math.exp(min(avg_tf, 20.0))),
            "rollout_nll": avg_rollout_nll,
            "exposure_gap_nll": avg_rollout_nll - avg_tf,
            "rollout_drift_mean": float(np.mean(mean_drift_curve)),
            "rollout_drift_final": float(mean_drift_curve[-1]),
            "rollout_top1_acc": float(np.mean(top1_accs)),
            "rollout_top5_acc": float(np.mean(top5_accs)),
            "tokens_per_sec": tps,
            "rollout_ms_per_sample": ms_per_item,
            fd_name: fd_score,
        }
        return metrics, mean_drift_curve
