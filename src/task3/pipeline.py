from __future__ import annotations

from pathlib import Path
from contextlib import nullcontext

import torch
from torch import nn
from tqdm import tqdm

from src.data import CharVocab, WordVocab, tokenize_words
from src.config import (
    ensure_output_dirs,
    load_yaml,
    read_lines,
    resolve_device,
    seed_everything,
    write_json,
    write_text,
)
from src.metrics import corpus_level_metrics, perplexity_from_loss
from src.task1.model import CharLSTMDecryptor, CharRNNDecryptor
from src.task2.model_ssm import SSMNextWordModel
from src.task2.model_bilstm import BiLSTMMaskedLM
from src.utils.hf_wandb import pull_from_hub


def _load_bundle(path: str, source_cfg: dict) -> dict:
    load_path = path
    if source_cfg.get("source", "local") == "hf":
        load_path = pull_from_hub(
            repo_id=source_cfg["hf_repo_id"],
            filename=source_cfg.get("hf_filename", Path(path).name),
            local_dir=str(Path(path).parent),
            token=source_cfg.get("hf_token"),
        )
    bundle = torch.load(load_path, map_location="cpu", weights_only=False)
    bundle["_loaded_path"] = load_path
    return bundle


def _build_decrypt_model(bundle: dict, device: torch.device) -> tuple[nn.Module, CharVocab, int]:
    vocab_itos = bundle["vocab_itos"]
    vocab = CharVocab(stoi={t: i for i, t in enumerate(vocab_itos)}, itos=vocab_itos)
    model_type = bundle["model_type"]
    model_args = bundle["model_args"]

    dropout = float(model_args.get("dropout", 0.0))
    if model_type == "rnn":
        model = CharRNNDecryptor(
            vocab_size=len(vocab),
            embed_dim=int(model_args["embed_dim"]),
            hidden_dim=int(model_args["hidden_dim"]),
            pad_id=int(model_args["pad_id"]),
            dropout=dropout,
        )
    elif model_type == "lstm":
        model = CharLSTMDecryptor(
            vocab_size=len(vocab),
            embed_dim=int(model_args["embed_dim"]),
            hidden_dim=int(model_args["hidden_dim"]),
            pad_id=int(model_args["pad_id"]),
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unsupported decryption model type: {model_type}")

    model.load_state_dict(bundle["model_state_dict"])
    model.to(device)
    model.eval()
    return model, vocab, int(model_args.get("pad_id", vocab.pad_id))


def _build_lm_model(bundle: dict, lm_type: str, device: torch.device) -> tuple[nn.Module, WordVocab, dict]:
    vocab = WordVocab(stoi={t: i for i, t in enumerate(bundle["vocab_itos"])}, itos=bundle["vocab_itos"])
    args = bundle["model_args"]

    if lm_type == "ssm":
        model = SSMNextWordModel(
            vocab_size=len(vocab),
            embed_dim=int(args["embed_dim"]),
            state_dim=int(args["state_dim"]),
            pad_id=vocab.pad_id,
        )
    elif lm_type == "bilstm":
        model = BiLSTMMaskedLM(
            vocab_size=len(vocab),
            embed_dim=int(args["embed_dim"]),
            hidden_dim=int(args["hidden_dim"]),
            pad_id=vocab.pad_id,
        )
    else:
        raise ValueError(f"Unsupported lm_type: {lm_type}")

    model.load_state_dict(bundle["model_state_dict"])
    model.to(device)
    model.eval()
    return model, vocab, args


def _decrypt_text(
    model: nn.Module,
    vocab: CharVocab,
    cipher_text: str | list[str],
    seq_len: int,
    device: torch.device,
    use_amp: bool,
    decode_batch_chunks: int,
    desc: str | None = None,
) -> str:
    ids = vocab.encode_text(cipher_text)
    out: list[int] = []
    starts = list(range(0, len(ids), seq_len))
    pad_id = vocab.pad_id
    with torch.no_grad():
        iterator = tqdm(range(0, len(starts), decode_batch_chunks), desc=desc, leave=False)
        for base in iterator:
            chunk_starts = starts[base : base + decode_batch_chunks]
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
            pred = logits.argmax(dim=-1).tolist()
            for row, real_len in enumerate(lengths):
                out.extend(pred[row][:real_len])
    return vocab.decode_text(out)


def _ssm_correct(tokens: list[str], model: SSMNextWordModel, vocab: WordVocab, context_size: int, threshold: float, device: torch.device, use_amp: bool, desc: str | None = None) -> list[str]:
    if len(tokens) <= context_size:
        return tokens

    corrected = list(tokens)
    with torch.no_grad():
        iterator = tqdm(range(context_size, len(corrected)), desc=desc, leave=False)
        for i in iterator:
            ctx = corrected[i - context_size : i]
            x = torch.tensor([vocab.encode(ctx)], dtype=torch.long, device=device)
            amp_ctx = torch.amp.autocast(device_type="cuda", enabled=use_amp) if use_amp else nullcontext()
            with amp_ctx:
                logits = model(x).squeeze(0)
            probs = torch.softmax(logits, dim=-1)

            cur_id = vocab.stoi.get(corrected[i], vocab.stoi["<unk>"])
            cur_prob = float(probs[cur_id])
            top_prob, top_id = torch.max(probs, dim=0)
            if float(top_prob) - cur_prob > threshold:
                candidate = vocab.itos[int(top_id)]
                if candidate not in {"<pad>", "<unk>", "<mask>"}:
                    corrected[i] = candidate

    return corrected


def _bilstm_correct(tokens: list[str], model: BiLSTMMaskedLM, vocab: WordVocab, seq_len: int, threshold: float, device: torch.device, use_amp: bool, desc: str | None = None) -> list[str]:
    if not tokens:
        return tokens

    corrected = list(tokens)
    half = max(1, seq_len // 2)

    with torch.no_grad():
        iterator = tqdm(range(len(corrected)), desc=desc, leave=False)
        for i in iterator:
            left = max(0, i - half)
            right = min(len(corrected), left + seq_len)
            left = max(0, right - seq_len)

            window = corrected[left:right]
            pos = i - left

            ids = vocab.encode(window)
            if pos < 0 or pos >= len(ids):
                continue
            ids[pos] = vocab.mask_id

            attn = [1] * len(ids)
            if len(ids) < seq_len:
                pad_n = seq_len - len(ids)
                ids += [vocab.pad_id] * pad_n
                attn += [0] * pad_n

            x = torch.tensor([ids], dtype=torch.long, device=device)
            a = torch.tensor([attn], dtype=torch.long, device=device)
            amp_ctx = torch.amp.autocast(device_type="cuda", enabled=use_amp) if use_amp else nullcontext()
            with amp_ctx:
                logits = model(x, attention_mask=a).squeeze(0)[pos]
            probs = torch.softmax(logits, dim=-1)

            cur_id = vocab.stoi.get(corrected[i], vocab.stoi["<unk>"])
            cur_prob = float(probs[cur_id])
            top_prob, top_id = torch.max(probs, dim=0)
            if float(top_prob) - cur_prob > threshold:
                candidate = vocab.itos[int(top_id)]
                if candidate not in {"<pad>", "<unk>", "<mask>"}:
                    corrected[i] = candidate

    return corrected


def _ssm_perplexity(
    text: str,
    model: SSMNextWordModel,
    vocab: WordVocab,
    context_size: int,
    device: torch.device,
    use_amp: bool,
    batch_size: int,
    desc: str | None = None,
) -> float:
    tokens = tokenize_words(text)
    ids = vocab.encode(tokens)
    if len(ids) <= context_size:
        return float("inf")

    criterion = nn.CrossEntropyLoss(reduction="sum")
    batch_size = max(1, int(batch_size))
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        starts = list(range(context_size, len(ids)))
        iterator = tqdm(range(0, len(starts), batch_size), desc=desc, leave=False)
        for base in iterator:
            batch_pos = starts[base : base + batch_size]
            x_batch = [ids[i - context_size : i] for i in batch_pos]
            y_batch = [ids[i] for i in batch_pos]
            x = torch.tensor(x_batch, dtype=torch.long, device=device)
            y = torch.tensor(y_batch, dtype=torch.long, device=device)
            amp_ctx = torch.amp.autocast(device_type="cuda", enabled=use_amp) if use_amp else nullcontext()
            with amp_ctx:
                logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item())
            total_count += int(y.numel())

    avg_loss = total_loss / max(total_count, 1)
    return perplexity_from_loss(avg_loss)


def _bilstm_pseudo_perplexity(
    text: str,
    model: BiLSTMMaskedLM,
    vocab: WordVocab,
    seq_len: int,
    device: torch.device,
    use_amp: bool,
    batch_size: int,
    desc: str | None = None,
) -> float:
    tokens = tokenize_words(text)
    if not tokens:
        return float("inf")

    criterion = nn.CrossEntropyLoss(reduction="sum")
    half = max(1, seq_len // 2)
    batch_size = max(1, int(batch_size))
    total_loss = 0.0
    total_count = 0

    with torch.no_grad():
        iterator = tqdm(range(0, len(tokens), batch_size), desc=desc, leave=False)
        for base in iterator:
            batch_pos = list(range(base, min(len(tokens), base + batch_size)))
            x_batch: list[list[int]] = []
            a_batch: list[list[int]] = []
            target_batch: list[int] = []
            pos_batch: list[int] = []

            for i in batch_pos:
                left = max(0, i - half)
                right = min(len(tokens), left + seq_len)
                left = max(0, right - seq_len)

                window = tokens[left:right]
                pos = i - left
                ids = vocab.encode(window)
                if pos < 0 or pos >= len(ids):
                    continue

                target_id = ids[pos]
                ids[pos] = vocab.mask_id

                attn = [1] * len(ids)
                if len(ids) < seq_len:
                    pad_n = seq_len - len(ids)
                    ids += [vocab.pad_id] * pad_n
                    attn += [0] * pad_n

                x_batch.append(ids)
                a_batch.append(attn)
                target_batch.append(target_id)
                pos_batch.append(pos)

            if not x_batch:
                continue

            x = torch.tensor(x_batch, dtype=torch.long, device=device)
            a = torch.tensor(a_batch, dtype=torch.long, device=device)
            amp_ctx = torch.amp.autocast(device_type="cuda", enabled=use_amp) if use_amp else nullcontext()
            with amp_ctx:
                logits = model(x, attention_mask=a)
            rows = torch.arange(len(pos_batch), device=device)
            pos_idx = torch.tensor(pos_batch, dtype=torch.long, device=device)
            masked_logits = logits[rows, pos_idx, :]
            y = torch.tensor(target_batch, dtype=torch.long, device=device)
            loss = criterion(masked_logits, y)
            total_loss += float(loss.item())
            total_count += int(y.numel())

    avg_loss = total_loss / max(total_count, 1)
    return perplexity_from_loss(avg_loss)


def main(config_path: str, mode: str, **kwargs) -> None:
    del mode
    cfg = load_yaml(config_path)
    seed_everything(int(cfg["experiment"]["seed"]))
    ensure_output_dirs(cfg["output"]["base_dir"])

    device = resolve_device(cfg["experiment"].get("device", "auto"))
    lm_type = cfg["pipeline"]["lm_type"]
    tqdm.write(f"[task3_{lm_type}] device={device}")

    dec_bundle = _load_bundle(cfg["decryption"]["local_path"], cfg["decryption"])
    lm_bundle = _load_bundle(cfg["lm"]["local_path"], cfg["lm"])

    dec_model, dec_vocab, _ = _build_decrypt_model(dec_bundle, device)
    lm_model, lm_vocab, lm_args = _build_lm_model(lm_bundle, lm_type=lm_type, device=device)

    plain_text = "\n".join(read_lines(cfg["data"]["plain_path"]))

    noise_levels = cfg["data"]["noise_levels"]
    seq_len_dec = int(cfg["decryption"].get("decode_seq_len", cfg["pipeline"].get("decode_seq_len", 256)))

    context_size = int(lm_args.get("context_size", cfg["pipeline"].get("context_size", 5)))
    mlm_seq_len = int(lm_args.get("seq_len", cfg["pipeline"].get("mlm_seq_len", 32)))
    threshold = float(cfg["pipeline"].get("replace_threshold", 0.35))
    use_amp = bool(cfg["pipeline"].get("use_amp", True)) and device.type == "cuda"
    decode_batch_chunks = int(cfg["pipeline"].get("decode_batch_chunks", 256))
    ssm_ppl_batch_size = int(cfg["pipeline"].get("ssm_ppl_batch_size", 512))
    bilstm_ppl_batch_size = int(cfg["pipeline"].get("bilstm_ppl_batch_size", 256))

    lines: list[str] = [
        f"Task3 Pipeline with LM={lm_type.upper()}",
        f"Decryption Checkpoint: {dec_bundle['_loaded_path']}",
        f"LM Checkpoint: {lm_bundle['_loaded_path']}",
        "",
    ]

    metrics_dump: dict[str, dict] = {}

    for level in tqdm(noise_levels, desc="task3 noise levels"):
        tqdm.write(f"[task3_{lm_type}] noise={level} load_cipher")
        cipher_path = cfg["data"]["cipher_pattern"].format(level)
        cipher_lines = read_lines(cipher_path)
        cipher_tokens = []
        for line in cipher_lines:
            i = 0
            while i < len(line):
                if line[i] == '9':
                    cipher_tokens.append('9')
                    i += 1
                else:
                    cipher_tokens.append(line[i:i+2])
                    i += 2
            cipher_tokens.append("\n")
        if cipher_tokens:
            cipher_tokens.pop()

        tqdm.write(f"[task3_{lm_type}] noise={level} decrypt_start")
        baseline = _decrypt_text(
            dec_model, dec_vocab, cipher_tokens, seq_len=seq_len_dec, device=device,
            use_amp=use_amp, decode_batch_chunks=decode_batch_chunks, desc=f"decrypt noise {level}",
        )

        tqdm.write(f"[task3_{lm_type}] noise={level} correction_start")
        corrected_lines: list[str] = []
        for line in tqdm(baseline.split("\n"), desc=f"correct noise {level}", leave=False):
            tok = tokenize_words(line)
            if lm_type == "ssm":
                corrected_tokens = _ssm_correct(tok, model=lm_model, vocab=lm_vocab, context_size=context_size, threshold=threshold, device=device, use_amp=use_amp)
            else:
                corrected_tokens = _bilstm_correct(tok, model=lm_model, vocab=lm_vocab, seq_len=mlm_seq_len, threshold=threshold, device=device, use_amp=use_amp)
            corrected_lines.append(" ".join(corrected_tokens))

        corrected = "\n".join(corrected_lines)

        tqdm.write(f"[task3_{lm_type}] noise={level} perplexity_start")
        if lm_type == "ssm":
            lm_ppl_baseline = _ssm_perplexity(baseline, lm_model, lm_vocab, context_size=context_size, device=device, use_amp=use_amp, batch_size=ssm_ppl_batch_size, desc=f"baseline ppl noise {level}")
            lm_ppl_corrected = _ssm_perplexity(corrected, lm_model, lm_vocab, context_size=context_size, device=device, use_amp=use_amp, batch_size=ssm_ppl_batch_size, desc=f"corrected ppl noise {level}")
        else:
            lm_ppl_baseline = _bilstm_pseudo_perplexity(baseline, lm_model, lm_vocab, seq_len=mlm_seq_len, device=device, use_amp=use_amp, batch_size=bilstm_ppl_batch_size, desc=f"baseline ppl noise {level}")
            lm_ppl_corrected = _bilstm_pseudo_perplexity(corrected, lm_model, lm_vocab, seq_len=mlm_seq_len, device=device, use_amp=use_amp, batch_size=bilstm_ppl_batch_size, desc=f"corrected ppl noise {level}")

        tqdm.write(f"[task3_{lm_type}] noise={level} corpus_metrics_start")
        base_metrics = corpus_level_metrics(baseline, plain_text)
        corr_metrics = corpus_level_metrics(corrected, plain_text)
        tqdm.write(f"[task3_{lm_type}] noise={level} corpus_metrics_done")

        base_metrics["lm_perplexity"] = lm_ppl_baseline
        corr_metrics["lm_perplexity"] = lm_ppl_corrected

        metrics_dump[f"noise_{level}"] = {
            "decryption_only": base_metrics,
            f"decryption_plus_{lm_type}": corr_metrics,
        }

        lines.extend([
            f"Noise Level: {level}",
            "Decryption only:",
            f"  char_acc={base_metrics['char_accuracy']:.6f} word_acc={base_metrics['word_accuracy']:.6f} lev={base_metrics['levenshtein']:.0f}",
            f"  bleu={base_metrics['bleu']:.6f} rouge_l={base_metrics['rouge_l_f1']:.6f} ppl={base_metrics['lm_perplexity']:.6f}",
            f"Decryption + {lm_type.upper()}:",
            f"  char_acc={corr_metrics['char_accuracy']:.6f} word_acc={corr_metrics['word_accuracy']:.6f} lev={corr_metrics['levenshtein']:.0f}",
            f"  bleu={corr_metrics['bleu']:.6f} rouge_l={corr_metrics['rouge_l_f1']:.6f} ppl={corr_metrics['lm_perplexity']:.6f}",
            "",
            "Baseline sample (first 300 chars):",
            baseline[:300],
            "",
            "Corrected sample (first 300 chars):",
            corrected[:300],
            "",
        ])

    tqdm.write(f"[task3_{lm_type}] write_outputs")
    write_text(cfg["output"]["result_path"], "\n".join(lines))
    write_json(cfg["output"]["log_path"], metrics_dump)
    tqdm.write(f"[task3_{lm_type}] evaluate_done")
