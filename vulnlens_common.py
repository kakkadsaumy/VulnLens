"""
VulnLens shared helpers. Used by training (vulnlens_final.py), evaluation (vulnlens_eval.py)
and the demo app (app.py), so that every part cleans, abstracts and truncates code identically.
"""
import re
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score)

# ---------------------------------------------------------------- code cleaning
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def clean_code(code: str) -> str:
    """Remove comments (they can leak hints like 'fix overflow') but keep line structure."""
    code = _COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), code)
    return re.sub(r"\n\s*\n+", "\n", code).strip()


# ---------------------------------------------------------------- identifier abstraction
# Keywords, standard types and common libc/POSIX functions are KEPT (they carry security meaning).
# Every other identifier (project-specific names) is renamed v0, v1, ... in order of first appearance,
# so the model sees the structure of the code but not the project's vocabulary.
KEEP = set("""
auto break case char const continue default do double else enum extern float for goto if inline int long
register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while
bool true false NULL nullptr class namespace template typename this new delete public private protected
virtual operator try catch throw using friend explicit mutable constexpr static_cast dynamic_cast
reinterpret_cast const_cast uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t size_t
ssize_t off_t ptrdiff_t intptr_t uintptr_t wchar_t FILE
malloc calloc realloc free memcpy memmove memset memcmp memchr strcpy strncpy strcat strncat strcmp
strncmp strlen strchr strrchr strstr strdup strndup sprintf snprintf vsnprintf vsprintf printf fprintf
scanf sscanf fscanf gets fgets puts fputs getc fgetc putc fputc read write open close fopen fclose fread
fwrite fseek ftell lseek mmap munmap alloca assert abort exit atoi atol atof strtol strtoul strtoll
strtoull strtod rand srand time getenv setenv system execve execl popen ntohl ntohs htonl htons bcopy
bzero recv send recvfrom sendto socket bind listen accept connect stat fstat access unlink chmod chown
pthread_mutex_lock pthread_mutex_unlock main
""".split())

_TOK = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[A-Za-z_][A-Za-z0-9_]*')


def abstract_ids(code: str) -> str:
    seen = {}

    def sub(m):
        s = m.group(0)
        if s[0] == '"':
            return '""'                      # drop project-specific message strings
        if s[0] == "'" or s in KEEP:
            return s
        return seen.setdefault(s, f"v{len(seen)}")

    return _TOK.sub(sub, code)


def prepare_code(code: str, abstract: bool = False) -> str:
    c = clean_code(code)
    return abstract_ids(c) if abstract else c


# ---------------------------------------------------------------- tokenisation / truncation
def encode_ids(tok, codes, max_len=512, mode="head", chunk=2000):
    """Return lists of token ids INCLUDING <s> and </s>, at most max_len long.
    mode='head'      keep the first max_len-2 tokens (what the Review 2 model did)
    mode='headtail'  keep the first half and the last half, so the end of long functions is visible"""
    keep = max_len - 2
    out = []
    old = tok.model_max_length
    tok.model_max_length = 10 ** 9           # we truncate ourselves; silence the length warning
    codes = list(codes)
    for i in range(0, len(codes), chunk):
        ids = tok(codes[i:i + chunk], add_special_tokens=False, truncation=False)["input_ids"]
        for x in ids:
            if len(x) > keep:
                if mode == "headtail":
                    h = keep // 2
                    x = x[:h] + x[-(keep - h):]
                else:
                    x = x[:keep]
            out.append([tok.cls_token_id] + x + [tok.sep_token_id])
    tok.model_max_length = old
    return out


# ---------------------------------------------------------------- metrics
def best_f1_threshold(y_true, scores):
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def recall_at_top_k(y_true, scores, k=0.10):
    y_true = np.asarray(y_true)
    n_top = max(1, int(round(len(y_true) * k)))
    order = np.argsort(-np.asarray(scores), kind="stable")[:n_top]
    return float(y_true[order].sum() / max(1, y_true.sum())), float(y_true[order].mean())


def evaluate(y_true, scores, threshold):
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    pred = (scores >= threshold).astype(int)
    rec10, prec10 = recall_at_top_k(y_true, scores, 0.10)
    prev = float(y_true.mean())
    return {
        "n": int(len(y_true)), "prevalence": prev,
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "recall_top10": rec10, "precision_top10": prec10,
        "lift_top10": float(prec10 / prev) if prev > 0 else float("nan"),
    }
