from __future__ import annotations

from pathlib import Path
import os
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import MaskedLanguageModelDataset, WordVocab, tokenize_words
from src.config import (
    ensure_output_dirs,
    load_yaml,
    read_text,
    resolve_device,
    seed_everything,
    write_json,
    write_text,
)
from src.metrics import perplexity_from_loss
from src.plotting import save_loss_plot
from src.task2.model_bilstm import BiLSTMMaskedLM
from src.utils.hf_wandb import finish_wandb, init_wandb, log_wandb, pull_from_hub, push_to_hub


def _split_tokens(tokens: list[str], train_ratio: float, val_ratio: float) -> tuple[list[str], list[str], list[str]]:
    n = len(tokens)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return tokens[:train_end], tokens[train_end:val_end], tokens[val_end:]


def _run_epoch(
    model: BiLSTMMaskedLM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
    grad_accum_steps: int = 1,
    desc: str | None = None,
) -> float:
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss = 0.0
    total_batches = 0
    is_train = optimizer is not None
    model.train(is_train)

    for i, (x, labels, attn) in enumerate(tqdm(loader, desc=desc)):
        non_block = device.type == "cuda"
        x = x.to(device, non_blocking=non_block)
        labels = labels.to(device, non_blocking=non_block)
        attn = attn.to(device, non_blocking=non_block)

        if is_train and i % grad_accum_steps == 0:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x, attention_mask=attn)
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                loss = loss / grad_accum_steps
            if is_train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if (i + 1) % grad_accum_steps == 0 or (i + 1) == len(loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                else:
                    loss.backward()
                    if (i + 1) % grad_accum_steps == 0 or (i + 1) == len(loader):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()

        total_loss += float(loss.item() * grad_accum_steps)
        total_batches += 1

    return total_loss / max(total_batches, 1)


def _save_bundle(path: str, model: BiLSTMMaskedLM, vocab: WordVocab, model_cfg: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_itos": vocab.itos,
            "model_args": model_cfg,
        },
        path,
    )


def _save_training_state(
    path: str,
    model: BiLSTMMaskedLM,
    vocab: WordVocab,
    model_cfg: dict,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    train_losses: list[float],
    val_losses: list[float],
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "vocab_itos": vocab.itos,
        "model_args": model_cfg,
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "train_loss": train_losses,
        "val_loss": val_losses,
    }
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(payload, path)


def _load_bundle(path: str, device: torch.device) -> tuple[BiLSTMMaskedLM, WordVocab, dict]:
    bundle = torch.load(path, map_location=device, weights_only=False)
    vocab = WordVocab(stoi={tok: i for i, tok in enumerate(bundle["vocab_itos"])}, itos=bundle["vocab_itos"])
    args = bundle["model_args"]
    model = BiLSTMMaskedLM(
        vocab_size=len(vocab),
        embed_dim=int(args["embed_dim"]),
        hidden_dim=int(args["hidden_dim"]),
        pad_id=vocab.pad_id,
    ).to(device)
    model.load_state_dict(bundle["model_state_dict"])
    return model, vocab, args


def main(config_path: str, mode: str, **kwargs) -> None:
    cfg = load_yaml(config_path)
    seed_everything(int(cfg["experiment"]["seed"]))
    ensure_output_dirs(cfg["output"]["base_dir"])

    device = resolve_device(cfg["experiment"].get("device", "auto"))
    tqdm.write(f"[task2_bilstm] device={device}")

    text = read_text(cfg["data"]["plain_path"])
    tokens = tokenize_words(text, lowercase=bool(cfg["data"].get("lowercase", False)))

    if mode == "evaluate":
        train_tokens, val_tokens, test_tokens = [], [], tokens
    else:
        train_tokens, val_tokens, test_tokens = _split_tokens(tokens, float(cfg["training"]["train_ratio"]), float(cfg["training"]["val_ratio"]))

    vocab = WordVocab.build(train_tokens, min_freq=int(cfg["data"].get("min_freq", 1))) if train_tokens else None
    ckpt_path = cfg["checkpoint"]["local_path"]
    ckpt_filename = cfg["checkpoint"].get("hf_filename", Path(ckpt_path).name)

    seq_len = int(cfg["model"]["seq_len"])
    model_cfg = {
        "embed_dim": int(cfg["model"]["embed_dim"]),
        "hidden_dim": int(cfg["model"]["hidden_dim"]),
        "seq_len": seq_len,
        "mask_prob": float(cfg["model"]["mask_prob"]),
    }

    cpu_count = os.cpu_count() or 1
    loader_workers = int(cfg["training"].get("num_workers", min(6, max(1, cpu_count - 1))))
    loader_kwargs = {
        "pin_memory": device.type == "cuda",
        "num_workers": loader_workers,
        "persistent_workers": loader_workers > 0,
    }
    if loader_workers > 0:
        loader_kwargs["prefetch_factor"] = int(cfg["training"].get("prefetch_factor", 4))

    tracking_cfg = cfg.get("tracking", {})
    use_wandb = bool(tracking_cfg.get("use_wandb", False))
    run = None

    if mode in {"train", "both"}:
        train_ids = vocab.encode(train_tokens)
        val_ids = vocab.encode(val_tokens)

        train_ds = MaskedLanguageModelDataset(token_ids=train_ids, seq_len=seq_len, mask_id=vocab.mask_id, pad_id=vocab.pad_id, mask_prob=float(cfg["model"]["mask_prob"]), seed=int(cfg["experiment"]["seed"]), stride=int(cfg["model"].get("stride", max(1, seq_len // 2))))
        val_ds = MaskedLanguageModelDataset(token_ids=val_ids, seq_len=seq_len, mask_id=vocab.mask_id, pad_id=vocab.pad_id, mask_prob=float(cfg["model"]["mask_prob"]), seed=int(cfg["experiment"]["seed"]) + 1, stride=int(cfg["model"].get("stride", max(1, seq_len // 2))))

        train_loader = DataLoader(train_ds, batch_size=int(cfg["training"]["batch_size"]), shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_ds, batch_size=int(cfg["training"]["batch_size"]), shuffle=False, **loader_kwargs)

        model = BiLSTMMaskedLM(vocab_size=len(vocab), embed_dim=int(cfg["model"]["embed_dim"]), hidden_dim=int(cfg["model"]["hidden_dim"]), pad_id=vocab.pad_id).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["lr"]))
        use_amp = bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        grad_accum_steps = int(cfg["training"].get("grad_accum_steps", 1))

        start_epoch = 1
        train_losses: list[float] = []
        val_losses: list[float] = []
        best_val = float("inf")
        resume_enabled = bool(cfg["training"].get("resume", True))
        if resume_enabled and Path(ckpt_path).exists():
            resume_bundle = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(resume_bundle["model_state_dict"])
            if "optimizer_state_dict" in resume_bundle:
                optimizer.load_state_dict(resume_bundle["optimizer_state_dict"])
            if use_amp and "scaler_state_dict" in resume_bundle:
                scaler.load_state_dict(resume_bundle["scaler_state_dict"])
            train_losses = list(resume_bundle.get("train_loss", []))
            val_losses = list(resume_bundle.get("val_loss", []))
            start_epoch = int(resume_bundle.get("epoch", 0)) + 1
            if val_losses:
                best_val = min(val_losses)
            tqdm.write(f"[task2_bilstm] resume_from={ckpt_path} next_epoch={start_epoch}")

        if use_wandb:
            run = init_wandb(project=tracking_cfg.get("project", "inlp-a3"), config=cfg, name=tracking_cfg.get("run_name", "task2_bilstm"))

        total_epochs = int(cfg["training"]["epochs"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-6)
        epoch_iter = tqdm(range(start_epoch, total_epochs + 1), desc="task2_bilstm epochs")
        for epoch in epoch_iter:
            train_loss = _run_epoch(model, train_loader, optimizer, device, scaler=scaler, use_amp=use_amp, grad_accum_steps=grad_accum_steps, desc=f"task2_bilstm train epoch {epoch}")
            val_loss = _run_epoch(model, val_loader, None, device, scaler=None, use_amp=use_amp, grad_accum_steps=1, desc=f"task2_bilstm val epoch {epoch}")
            scheduler.step()
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            epoch_iter.set_postfix(train_loss=f"{train_loss:.4f}", val_loss=f"{val_loss:.4f}")

            _save_training_state(path=ckpt_path, model=model, vocab=vocab, model_cfg=model_cfg, optimizer=optimizer, scaler=scaler if use_amp else None, epoch=epoch, train_losses=train_losses, val_losses=val_losses)
            if val_loss <= best_val:
                best_val = val_loss
                _save_bundle(str(Path(ckpt_path).with_suffix(".best.pt")), model, vocab, model_cfg)

            if use_wandb:
                log_wandb({"train_loss": train_loss, "val_loss": val_loss, "val_ppl": perplexity_from_loss(val_loss)}, step=epoch)

            tqdm.write(f"[task2_bilstm] epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        _save_bundle(path=ckpt_path, model=model, vocab=vocab, model_cfg=model_cfg)

        if bool(cfg["checkpoint"].get("push_to_hf", False)):
            push_to_hub(path=ckpt_path, repo_id=cfg["checkpoint"]["hf_repo_id"], path_in_repo=ckpt_filename, token=cfg["checkpoint"].get("hf_token"))

        save_loss_plot(train_losses, val_losses, "Task2 BiLSTM MLM Loss", cfg["output"]["plot_path"])
        write_json(cfg["output"]["log_path"], {"train_loss": train_losses, "val_loss": val_losses, "device": str(device)})

        if run is not None:
            finish_wandb()

    if mode in {"evaluate", "both"}:
        tqdm.write("[task2_bilstm] evaluate start")
        load_path = ckpt_path
        if cfg["checkpoint"].get("load_source", "local") == "hf":
            load_path = pull_from_hub(repo_id=cfg["checkpoint"]["hf_repo_id"], filename=ckpt_filename, local_dir=str(Path(ckpt_path).parent), token=cfg["checkpoint"].get("hf_token"))

        model, vocab, model_args = _load_bundle(load_path, device)
        seq_len = int(model_args["seq_len"])

        test_ids = vocab.encode(test_tokens)
        test_ds = MaskedLanguageModelDataset(token_ids=test_ids, seq_len=seq_len, mask_id=vocab.mask_id, pad_id=vocab.pad_id, mask_prob=float(model_args["mask_prob"]), seed=int(cfg["experiment"]["seed"]) + 99, stride=int(cfg["model"].get("stride", max(1, seq_len // 2))))
        test_loader = DataLoader(test_ds, batch_size=int(cfg["training"]["batch_size"]), shuffle=False, **loader_kwargs)

        test_loss = _run_epoch(model, test_loader, None, device, scaler=None, use_amp=bool(cfg["training"].get("use_amp", True)) and device.type == "cuda", desc="task2_bilstm test")
        test_ppl = perplexity_from_loss(test_loss)

        samples: list[str] = []
        model.eval()
        with torch.no_grad():
            for i in tqdm(range(min(10, len(test_ds))), desc="task2_bilstm sample preview", leave=False):
                x, labels, attn = test_ds[i]
                non_block = device.type == "cuda"
                x_dev = x.unsqueeze(0).to(device, non_blocking=non_block)
                attn_dev = attn.unsqueeze(0).to(device, non_blocking=non_block)
                logits = model(x_dev, attention_mask=attn_dev).squeeze(0)

                masked_positions = (labels != -100).nonzero(as_tuple=True)[0].tolist()
                if not masked_positions:
                    continue

                pos = masked_positions[0]
                pred_id = int(logits[pos].argmax().item())
                gold_id = int(labels[pos].item())

                seq_words = vocab.decode(x.tolist())
                seq_words[pos] = "<mask>"
                samples.append(f"Input: {' '.join(seq_words)}")
                samples.append(f"Pred: {vocab.itos[pred_id]}")
                samples.append(f"Gold: {vocab.itos[gold_id]}")
                samples.append("")

        lines = [
            "Task2 Model: BiLSTM (Masked Language Modeling)",
            f"Checkpoint: {load_path}",
            f"Test Loss: {test_loss:.6f}",
            f"Perplexity: {test_ppl:.6f}",
            "",
            "Samples:",
            *samples,
        ]

        write_text(cfg["output"]["result_path"], "\n".join(lines))
        write_json(str(Path(cfg["output"]["log_path"]).with_name("task2_bilstm_eval_metrics.json")), {"test_loss": test_loss, "perplexity": test_ppl})
        tqdm.write("[task2_bilstm] evaluate done")
