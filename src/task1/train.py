from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from contextlib import nullcontext
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import CharVocab, CharWindowDataset
from src.config import (
    ensure_output_dirs,
    load_yaml,
    read_lines,
    resolve_device,
    seed_everything,
    write_json,
    write_text,
)
from src.metrics import corpus_level_metrics
from src.plotting import save_loss_plot
from src.task1.model import CharLSTMDecryptor, CharRNNDecryptor
from src.utils.hf_wandb import finish_wandb, init_wandb, log_wandb, pull_from_hub, push_to_hub


@dataclass
class SplitData:
    train_x: list[int]
    train_y: list[int]
    val_x: list[int]
    val_y: list[int]
    test_x: list[int]
    test_y: list[int]


def _split_ids(x: list[int], y: list[int], train_ratio: float, val_ratio: float) -> SplitData:
    n = min(len(x), len(y))
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return SplitData(
        train_x=x[:train_end],
        train_y=y[:train_end],
        val_x=x[train_end:val_end],
        val_y=y[train_end:val_end],
        test_x=x[val_end:],
        test_y=y[val_end:],
    )


def _build_model(model_type: str, vocab_size: int, embed_dim: int, hidden_dim: int, pad_id: int, dropout: float = 0.0) -> nn.Module:
    if model_type == "rnn":
        return CharRNNDecryptor(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim, pad_id=pad_id, dropout=dropout)
    if model_type == "lstm":
        return CharLSTMDecryptor(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim, pad_id=pad_id, dropout=dropout)
    raise ValueError(f"Unsupported model_type={model_type}")


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    pad_id: int,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
    desc: str | None = None,
) -> float:
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    total_loss = 0.0
    total_batches = 0

    is_train = optimizer is not None
    model.train(is_train)

    for x, y in tqdm(loader, desc=desc):
        non_block = device.type == "cuda"
        x = x.to(device, non_blocking=non_block)
        y = y.to(device, non_blocking=non_block)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            if is_train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

        total_loss += float(loss.item())
        total_batches += 1

    return total_loss / max(total_batches, 1)


def _decrypt_text(
    model: nn.Module,
    vocab: CharVocab,
    text: str | list[str],
    seq_len: int,
    device: torch.device,
    batch_chunks: int = 256,
    use_amp: bool = False,
    desc: str | None = None,
) -> str:
    model.eval()
    ids = vocab.encode_text(text)
    out_ids: list[int] = []
    starts = list(range(0, len(ids), seq_len))
    pad_id = vocab.pad_id

    with torch.no_grad():
        iterator = tqdm(range(0, len(starts), max(1, batch_chunks)), desc=desc)
        for base in iterator:
            chunk_starts = starts[base : base + max(1, batch_chunks)]
            chunks = [ids[s : s + seq_len] for s in chunk_starts]
            if not chunks:
                continue

            lengths = [len(c) for c in chunks]
            max_len = max(lengths)
            x = torch.full((len(chunks), max_len), fill_value=pad_id, dtype=torch.long, device=device)
            for row, chunk in enumerate(chunks):
                x[row, : len(chunk)] = torch.tensor(chunk, dtype=torch.long, device=device)

            amp_ctx = torch.amp.autocast(device_type="cuda", enabled=use_amp) if use_amp else nullcontext()
            with amp_ctx:
                logits = model(x)
            preds = logits.argmax(dim=-1).tolist()

            for row, real_len in enumerate(lengths):
                out_ids.extend(preds[row][:real_len])

    return vocab.decode_text(out_ids)


def _save_bundle(path: str, model: nn.Module, vocab: CharVocab, model_type: str, embed_dim: int, hidden_dim: int, pad_id: int, dropout: float = 0.0) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": model_type,
            "vocab_itos": vocab.itos,
            "model_args": {
                "embed_dim": embed_dim,
                "hidden_dim": hidden_dim,
                "pad_id": pad_id,
                "dropout": dropout,
            },
        },
        path,
    )


def _save_training_state(
    path: str,
    model: nn.Module,
    vocab: CharVocab,
    model_type: str,
    embed_dim: int,
    hidden_dim: int,
    pad_id: int,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    train_losses: list[float],
    val_losses: list[float],
    dropout: float = 0.0,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_type": model_type,
        "vocab_itos": vocab.itos,
        "model_args": {
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "pad_id": pad_id,
            "dropout": dropout,
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "train_loss": train_losses,
        "val_loss": val_losses,
    }
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(payload, path)


def _load_bundle(path: str, device: torch.device) -> tuple[nn.Module, CharVocab, str, dict]:
    bundle = torch.load(path, map_location=device, weights_only=False)
    vocab = CharVocab(stoi={t: i for i, t in enumerate(bundle["vocab_itos"])}, itos=bundle["vocab_itos"])
    model_type = bundle["model_type"]
    args = bundle["model_args"]
    model = _build_model(model_type, len(vocab), args["embed_dim"], args["hidden_dim"], args["pad_id"], dropout=float(args.get("dropout", 0.0)))
    model.load_state_dict(bundle["model_state_dict"])
    model.to(device)
    return model, vocab, model_type, args


def parse_cipher_lines(lines: list[str]) -> list[str]:
    tokens = []
    for line in lines:
        i = 0
        while i < len(line):
            if line[i] == '9':
                tokens.append('9')
                i += 1
            else:
                tokens.append(line[i:i+2])
                i += 2
        tokens.append("\n")
    if tokens:
        tokens.pop()
    return tokens


def run_task(config_path: str, mode: str, model_type: str) -> None:
    cfg = load_yaml(config_path)
    seed_everything(int(cfg["experiment"]["seed"]))
    out_dirs = ensure_output_dirs(cfg["output"]["base_dir"])

    device = resolve_device(cfg["experiment"].get("device", "auto"))
    tqdm.write(f"[task1_{model_type}] device={device}")
    plain_lines = read_lines(cfg["data"]["plain_path"])
    cipher_lines = read_lines(cfg["data"]["cipher_path"])

    plain_text = "\n".join(plain_lines)
    cipher_tokens = parse_cipher_lines(cipher_lines)

    train_cfg = cfg["training"]
    seq_len = int(train_cfg["seq_len"])

    ckpt_cfg = cfg["checkpoint"]
    ckpt_path = ckpt_cfg["local_path"]

    tracking_cfg = cfg.get("tracking", {})
    use_wandb = bool(tracking_cfg.get("use_wandb", False))
    run = None

    if mode in {"train", "both"}:
        vocab = CharVocab.build([plain_text, cipher_tokens])
        cipher_ids = vocab.encode_text(cipher_tokens)
        plain_ids = vocab.encode_text(plain_text)
        split = _split_ids(cipher_ids, plain_ids, float(train_cfg["train_ratio"]), float(train_cfg["val_ratio"]))

        train_ds = CharWindowDataset(split.train_x, split.train_y, seq_len=seq_len, stride=int(train_cfg["stride"]), pad_id=vocab.pad_id)
        val_ds = CharWindowDataset(split.val_x, split.val_y, seq_len=seq_len, stride=int(train_cfg["stride"]), pad_id=vocab.pad_id)

        cpu_count = os.cpu_count() or 1
        loader_workers = int(train_cfg.get("num_workers", min(6, max(1, cpu_count - 1))))
        loader_kwargs = {
            "pin_memory": device.type == "cuda",
            "num_workers": loader_workers,
            "persistent_workers": loader_workers > 0,
        }
        if loader_workers > 0:
            loader_kwargs["prefetch_factor"] = int(train_cfg.get("prefetch_factor", 4))
        train_loader = DataLoader(train_ds, batch_size=int(train_cfg["batch_size"]), shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_ds, batch_size=int(train_cfg["batch_size"]), shuffle=False, **loader_kwargs)

        model = _build_model(
            model_type,
            vocab_size=len(vocab),
            embed_dim=int(cfg["model"]["embed_dim"]),
            hidden_dim=int(cfg["model"]["hidden_dim"]),
            pad_id=vocab.pad_id,
            dropout=float(cfg["model"].get("dropout", 0.0)),
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]))
        use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        start_epoch = 1
        train_losses: list[float] = []
        val_losses: list[float] = []
        best_val = float("inf")
        resume_enabled = bool(train_cfg.get("resume", True))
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
            tqdm.write(f"[task1_{model_type}] resume_from={ckpt_path} next_epoch={start_epoch}")

        if use_wandb:
            run = init_wandb(
                project=tracking_cfg.get("project", "inlp-a3"),
                config=cfg,
                name=tracking_cfg.get("run_name", f"task1_{model_type}"),
            )

        total_epochs = int(train_cfg["epochs"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-6)
        for _ in range(1, start_epoch):
            scheduler.step()
        epoch_iter = tqdm(range(start_epoch, total_epochs + 1), desc=f"task1_{model_type} epochs")
        for epoch in epoch_iter:
            train_loss = _run_epoch(
                model,
                train_loader,
                optimizer,
                vocab.pad_id,
                device,
                scaler=scaler,
                use_amp=use_amp,
                desc=f"task1_{model_type} train epoch {epoch}",
            )
            val_loss = _run_epoch(
                model,
                val_loader,
                None,
                vocab.pad_id,
                device,
                scaler=None,
                use_amp=use_amp,
                desc=f"task1_{model_type} val epoch {epoch}",
            )
            scheduler.step()
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            epoch_iter.set_postfix(train_loss=f"{train_loss:.4f}", val_loss=f"{val_loss:.4f}")

            _save_training_state(
                path=ckpt_path,
                model=model,
                vocab=vocab,
                model_type=model_type,
                embed_dim=int(cfg["model"]["embed_dim"]),
                hidden_dim=int(cfg["model"]["hidden_dim"]),
                pad_id=vocab.pad_id,
                optimizer=optimizer,
                scaler=scaler if use_amp else None,
                epoch=epoch,
                train_losses=train_losses,
                val_losses=val_losses,
                dropout=float(cfg["model"].get("dropout", 0.0)),
            )
            if val_loss <= best_val:
                best_val = val_loss
                best_path = str(Path(ckpt_path).with_suffix(".best.pt"))
                _save_bundle(
                    path=best_path,
                    model=model,
                    vocab=vocab,
                    model_type=model_type,
                    embed_dim=int(cfg["model"]["embed_dim"]),
                    hidden_dim=int(cfg["model"]["hidden_dim"]),
                    pad_id=vocab.pad_id,
                    dropout=float(cfg["model"].get("dropout", 0.0)),
                )

            if use_wandb:
                log_wandb({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)

            tqdm.write(f"[task1_{model_type}] epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        _save_bundle(
            path=ckpt_path,
            model=model,
            vocab=vocab,
            model_type=model_type,
            embed_dim=int(cfg["model"]["embed_dim"]),
            hidden_dim=int(cfg["model"]["hidden_dim"]),
            pad_id=vocab.pad_id,
            dropout=float(cfg["model"].get("dropout", 0.0)),
        )

        if bool(ckpt_cfg.get("push_to_hf", False)):
            push_to_hub(
                path=ckpt_path,
                repo_id=ckpt_cfg["hf_repo_id"],
                path_in_repo=ckpt_cfg.get("hf_filename", Path(ckpt_path).name),
                token=ckpt_cfg.get("hf_token"),
            )

        save_loss_plot(
            train_losses=train_losses,
            val_losses=val_losses,
            title=f"Task1 {model_type.upper()} Loss",
            path=cfg["output"]["plot_path"],
        )

        write_json(cfg["output"]["log_path"], {"train_loss": train_losses, "val_loss": val_losses, "device": str(device)})

        if run is not None:
            finish_wandb()

    if mode in {"evaluate", "both"}:
        source = ckpt_cfg.get("load_source", "local")
        load_path = ckpt_path
        if source == "hf":
            load_path = pull_from_hub(
                repo_id=ckpt_cfg["hf_repo_id"],
                filename=ckpt_cfg.get("hf_filename", Path(ckpt_path).name),
                local_dir=str(Path(ckpt_path).parent),
                token=ckpt_cfg.get("hf_token"),
            )

        model, vocab, _, _ = _load_bundle(load_path, device)
        eval_batch_chunks = int(train_cfg.get("eval_batch_chunks", 256))
        eval_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"

        tqdm.write(f"[task1_{model_type}] evaluate decrypt_start chunks={eval_batch_chunks}")

        pred_text = _decrypt_text(
            model,
            vocab,
            cipher_tokens,
            seq_len=seq_len,
            device=device,
            batch_chunks=eval_batch_chunks,
            use_amp=eval_amp,
            desc=f"task1_{model_type} evaluate decrypt",
        )
        tqdm.write(f"[task1_{model_type}] evaluate metrics_start")
        metrics = corpus_level_metrics(pred_text=pred_text, target_text=plain_text)
        tqdm.write(f"[task1_{model_type}] evaluate metrics_done")

        sample_count = int(cfg["output"].get("sample_count", 5))
        pred_lines = pred_text.split("\n")
        lines = [
            f"Task1 Model: {model_type.upper()}",
            f"Checkpoint: {load_path}",
            f"Char Accuracy: {metrics['char_accuracy']:.6f}",
            f"Word Accuracy: {metrics['word_accuracy']:.6f}",
            f"Levenshtein: {metrics['levenshtein']:.0f}",
            "",
            "Samples:",
        ]

        for idx in range(min(sample_count, len(plain_lines), len(pred_lines))):
            lines.append(f"[{idx}] CIPHER: {cipher_lines[idx]}")
            lines.append(f"[{idx}] PRED  : {pred_lines[idx]}")
            lines.append(f"[{idx}] GOLD  : {plain_lines[idx]}")
            lines.append("")

        lines.append("Full prediction below:")
        lines.append(pred_text)

        write_text(cfg["output"]["result_path"], "\n".join(lines))
        write_json(
            str(Path(out_dirs["logs"]) / f"task1_{model_type}_eval_metrics.json"),
            metrics,
        )


def main(config_path: str, mode: str, **kwargs) -> None:
    model_type = "rnn" if "rnn" in Path(config_path).name else "lstm"
    run_task(config_path=config_path, mode=mode, model_type=model_type)
