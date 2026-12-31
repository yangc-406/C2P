"""
a_t 信号计算与 attention-drop 触发器。
Def-A 实现：ctx 集合 = demo + question + (可选)已检索文档。
"""
from typing import List, Tuple
import torch
import spacy

nlp = spacy.load("en_core_web_sm")


def compute_a_t_word_level(
    word_atten: torch.Tensor,
    ctx_word_ranges: List[Tuple[int, int]],
    eps: float = 1e-10,
) -> torch.Tensor:
    """
    输入:
        word_atten: shape (new_block_len_words, total_len_words)
                    新生成块每个 word 对所有 word 的 attention（已对头平均、按 word 聚合）
        ctx_word_ranges: ctx 在 merged_blocks 中的 word 区间 list，
                        每个区间是半开的 [l, r)
    输出:
        a_t: shape (new_block_len_words,)，每个新生成 word 的 a_t 标量
    """
    ctx_idx = []
    for (l, r) in ctx_word_ranges:
        ctx_idx.extend(range(l, r))
    ctx_idx = sorted(set(ctx_idx))
    if len(ctx_idx) == 0:
        return torch.zeros(word_atten.shape[0], device=word_atten.device)
    ctx_idx = torch.tensor(ctx_idx, dtype=torch.long, device=word_atten.device)

    mass_ctx = word_atten[:, ctx_idx].sum(dim=-1)
    mass_all = word_atten.sum(dim=-1).clamp_min(eps)
    a_t = mass_ctx / mass_all
    return a_t


def filter_content_words(new_block, tokenizer, space_token: str) -> List[int]:
    """
    返回 new_block 内是内容词（NOUN/ADJ/VERB/PROPN/NUM）的 word 索引列表。
    与原代码 generate.py 里 func_words 判定保持一致。
    """
    doc = nlp(new_block.text)
    real_words = set(tok.text for tok in doc
                     if tok.pos_ in ['NOUN', 'ADJ', 'VERB', 'PROPN', 'NUM'])
    content_idx = []
    for i, (tl, tr) in enumerate(new_block.range_):
        word = tokenizer.convert_tokens_to_string(new_block.tokens[tl:tr])
        if any(rw in word for rw in real_words):
            content_idx.append(i)
    return content_idx


def fill_nan_series(a_t: torch.Tensor) -> torch.Tensor:
    """前向填充 NaN，仍缺失则用块内均值，全缺失置 0。"""
    if not torch.isnan(a_t).any():
        return a_t
    a_t = a_t.clone()
    last_valid = None
    for i in range(len(a_t)):
        if torch.isnan(a_t[i]):
            if last_valid is not None:
                a_t[i] = last_valid
        else:
            last_valid = a_t[i].item()
    last_valid = None
    for i in range(len(a_t) - 1, -1, -1):
        if torch.isnan(a_t[i]):
            if last_valid is not None:
                a_t[i] = last_valid
        else:
            last_valid = a_t[i].item()
    if torch.isnan(a_t).any():
        valid = a_t[~torch.isnan(a_t)]
        fallback = valid.mean().item() if len(valid) > 0 else 0.0
        a_t = torch.nan_to_num(a_t, nan=fallback)
    return a_t


class AttentionDropDetector:
    """运行最大值的 attention-drop 触发器。

    drop_t = max(a_1..a_{t-1}) - a_t >= delta 时触发。
    """
    def __init__(self, delta: float, warmup: int = 2, use_prev_word: bool = True,
                 confirmations: int = 1):
        if confirmations < 1:
            raise ValueError("confirmations must be positive")
        self.delta = delta
        self.warmup = max(0, int(warmup))
        self.use_prev_word = use_prev_word
        self.confirmations = confirmations
        self.reset()

    def reset(self):
        self.running_max = None
        self.idx = 0
        self.triggered = False
        self.trigger_idx = None
        self.qualifying_words = 0

    def update(self, a_t_value: float) -> bool:
        """喂入一个 content-word 的 a_t，返回是否在这一步触发。"""
        if self.triggered:
            return False
        if self.running_max is None:
            self.running_max = a_t_value
            self.idx += 1
            return False
        drop = self.running_max - a_t_value
        in_warmup = self.idx < self.warmup
        if drop >= self.delta and not in_warmup:
            self.qualifying_words += 1
            if self.qualifying_words == self.confirmations:
                self.triggered = True
                onset = self.idx - self.confirmations + 1
                self.trigger_idx = onset - 1 if self.use_prev_word and onset > 0 else onset
        else:
            self.qualifying_words = 0
            if a_t_value > self.running_max:
                self.running_max = a_t_value
        self.idx += 1
        return self.triggered
