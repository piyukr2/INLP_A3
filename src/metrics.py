import math

from tqdm import tqdm

try:
    from rapidfuzz.distance import Levenshtein as _RapidLevenshtein
except Exception:
    _RapidLevenshtein = None


def character_accuracy(pred_text: str, target_text: str) -> float:
    n = min(len(pred_text), len(target_text))
    if n == 0:
        return 0.0
    if n >= 1_000_000:
        matches = 0
        for i in tqdm(range(n), total=n, desc="metrics char_accuracy", leave=True):
            if pred_text[i] == target_text[i]:
                matches += 1
    else:
        matches = sum(1 for i in range(n) if pred_text[i] == target_text[i])
    return matches / max(len(pred_text), len(target_text))


def word_accuracy(pred_text: str, target_text: str) -> float:
    pred_words = pred_text.split()
    target_words = target_text.split()
    n = min(len(pred_words), len(target_words))
    if n == 0:
        return 0.0
    if n >= 200_000:
        matches = 0
        for i in tqdm(range(n), total=n, desc="metrics word_accuracy", leave=True):
            if pred_words[i] == target_words[i]:
                matches += 1
    else:
        matches = sum(1 for i in range(n) if pred_words[i] == target_words[i])
    return matches / max(len(pred_words), len(target_words))


def levenshtein_distance(a: str, b: str) -> int:
    if _RapidLevenshtein is not None:
        return int(_RapidLevenshtein.distance(a, b))

    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            ins = curr[j - 1] + 1
            delete = prev[j] + 1
            subst = prev[j - 1] + (0 if ca == cb else 1)
            curr.append(min(ins, delete, subst))
        prev = curr
    return prev[-1]


def _ngrams(tokens: list[str], n: int) -> dict[tuple[str, ...], int]:
    out: dict[tuple[str, ...], int] = {}
    if len(tokens) < n:
        return out
    for i in range(len(tokens) - n + 1):
        key = tuple(tokens[i : i + n])
        out[key] = out.get(key, 0) + 1
    return out


def bleu_score(reference: str, hypothesis: str, max_n: int = 4) -> float:
    ref = reference.split()
    hyp = hypothesis.split()
    if not hyp:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        ref_counts = _ngrams(ref, n)
        hyp_counts = _ngrams(hyp, n)
        if not hyp_counts:
            precisions.append(1e-9)
            continue

        overlap = 0
        total = 0
        for gram, count in hyp_counts.items():
            total += count
            overlap += min(count, ref_counts.get(gram, 0))
        precisions.append(max(overlap / max(total, 1), 1e-9))

    geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    bp = 1.0 if len(hyp) > len(ref) else math.exp(1 - (len(ref) / max(len(hyp), 1)))
    return bp * geo_mean


def _lcs_len(a: list[str], b: list[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def rouge_l_f1(reference: str, hypothesis: str) -> float:
    ref = reference.split()
    hyp = hypothesis.split()
    if not ref or not hyp:
        return 0.0

    lcs = _lcs_len(ref, hyp)
    recall = lcs / len(ref)
    precision = lcs / len(hyp)
    if recall + precision == 0:
        return 0.0
    return 2 * recall * precision / (recall + precision)


def _sample_indices(n: int, max_items: int) -> list[int]:
    if n <= max_items:
        return list(range(n))
    step = n / max_items
    return [min(n - 1, int(i * step)) for i in range(max_items)]


def _linewise_levenshtein(pred_text: str, target_text: str, max_lines_exact: int = 3000) -> int:
    pred_lines = pred_text.splitlines()
    target_lines = target_text.splitlines()
    n = min(len(pred_lines), len(target_lines))

    total = 0
    if n > max_lines_exact:
        indices = _sample_indices(n, max_lines_exact)
        iterator = tqdm(indices, total=len(indices), desc="metrics linewise_levenshtein_sampled", leave=True)
        for i in iterator:
            total += levenshtein_distance(pred_lines[i], target_lines[i])
        mean_dist = total / max(len(indices), 1)
        total = int(round(mean_dist * n))
    else:
        iterator = tqdm(range(n), total=n, desc="metrics linewise_levenshtein", leave=True) if n >= 1000 else range(n)
        for i in iterator:
            total += levenshtein_distance(pred_lines[i], target_lines[i])

    if len(pred_lines) > n:
        total += sum(len(line) for line in pred_lines[n:])
    if len(target_lines) > n:
        total += sum(len(line) for line in target_lines[n:])
    return total


def _linewise_bleu_rouge(reference: str, hypothesis: str, max_lines: int = 10000) -> tuple[float, float]:
    ref_lines = reference.splitlines()
    hyp_lines = hypothesis.splitlines()
    n = min(len(ref_lines), len(hyp_lines))
    if n == 0:
        return 0.0, 0.0

    indices = _sample_indices(n, max_lines)
    iterator = tqdm(indices, total=len(indices), desc="metrics linewise_bleu_rouge", leave=True) if len(indices) >= 2000 else indices
    bleu_vals: list[float] = []
    rouge_vals: list[float] = []
    for i in iterator:
        bleu_vals.append(bleu_score(ref_lines[i], hyp_lines[i]))
        rouge_vals.append(rouge_l_f1(ref_lines[i], hyp_lines[i]))
    return sum(bleu_vals) / max(len(bleu_vals), 1), sum(rouge_vals) / max(len(rouge_vals), 1)


def perplexity_from_loss(loss: float) -> float:
    return float(math.exp(min(loss, 30.0)))


def corpus_level_metrics(pred_text: str, target_text: str) -> dict[str, float]:
    size_product = len(pred_text) * len(target_text)
    huge_corpus = size_product > 20_000_000

    tqdm.write("[metrics] char_accuracy_start")
    char_acc = character_accuracy(pred_text, target_text)
    tqdm.write("[metrics] char_accuracy_done")

    tqdm.write("[metrics] word_accuracy_start")
    word_acc = word_accuracy(pred_text, target_text)
    tqdm.write("[metrics] word_accuracy_done")

    if huge_corpus:
        tqdm.write("[metrics] linewise_metrics_start")
        lev = float(_linewise_levenshtein(pred_text, target_text, max_lines_exact=3000))
        bleu, rouge = _linewise_bleu_rouge(target_text, pred_text, max_lines=10000)
        tqdm.write("[metrics] linewise_metrics_done")
    else:
        tqdm.write("[metrics] full_metrics_start")
        lev = float(levenshtein_distance(pred_text, target_text))
        bleu = bleu_score(target_text, pred_text)
        rouge = rouge_l_f1(target_text, pred_text)
        tqdm.write("[metrics] full_metrics_done")

    return {
        "char_accuracy": char_acc,
        "word_accuracy": word_acc,
        "levenshtein": lev,
        "bleu": bleu,
        "rouge_l_f1": rouge,
    }
