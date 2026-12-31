from typing import List, Tuple, Optional
from dataclasses import dataclass
import logging
import string
import spacy
import torch
from torch import Tensor
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers import PreTrainedModel 
from retriever import BM25
from signal_extractor import compute_a_t_word_level, filter_content_words, fill_nan_series, AttentionDropDetector
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False


DEBUG = os.environ.get("AFLOW_DEBUG", "0") == "1"
FLAG = True
RS_THRESHOLD_MULTIPLIER = 1.5
RS_LATER_CONFIRMATIONS = 2
RS_MIN_ACCEPTED_CONTENT_WORDS = 12
RS_RETRIEVAL_CAP = 2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

nlp = spacy.load("en_core_web_sm")

@dataclass
class Block:
    text: str = None
    tokens: List[str] = None 
    range_: List[Tuple[int, int]] = None 
    @property
    def len_tokens(self):
        return len(self.tokens)
    @property
    def len_words(self):
        return len(self.range_)

# Merge tokens into words
def merge_blocks(blocks: List[Block]) -> Block:
    text = "".join([block.text for block in blocks])
    tokens = sum([block.tokens for block in blocks], [])
    range_ = []
    st = 0
    for block in blocks:
        if block.range_:
            for l, r in block.range_:
                range_.append((st+l, st+r))
            st = range_[-1][1]
    return Block(text=text, tokens=tokens, range_=range_)

class Counter:
    def __init__(self):
        self.retrieve = 0
        self.generate = 0
        self.hallucinated = 0
        self.token = 0
        self.sentence = 0
        self.trigger_token_indices = []
        self.attention_drop_max_values = []
        self.attention_drop_trigger_values = []

    def __copy__(self):
        copied = Counter()
        copied.retrieve = self.retrieve
        copied.generate = self.generate
        copied.hallucinated = self.hallucinated
        copied.token = self.token
        copied.sentence = self.sentence
        copied.trigger_token_indices = list(self.trigger_token_indices)
        copied.attention_drop_max_values = list(self.attention_drop_max_values)
        copied.attention_drop_trigger_values = list(self.attention_drop_trigger_values)
        return copied

    def add_generate(self, text, tokenizer):
        self.generate += 1
        ids = tokenizer(text, return_tensors="pt")['input_ids'][0].tolist()
        self.token += len(ids)
        sentences = [sent.text for sent in nlp(text).sents]
        self.sentence += len(sentences)

    def add_trigger_token(self, token_index: int):
        self.trigger_token_indices.append(int(token_index))

    def add_attention_drop(self, max_drop: float, trigger_drop: float = None):
        self.attention_drop_max_values.append(float(max_drop))
        if trigger_drop is not None:
            self.attention_drop_trigger_values.append(float(trigger_drop))

    def calc(self, other_counter):
        new_drop_values = self.attention_drop_max_values[len(other_counter.attention_drop_max_values):]
        new_trigger_values = self.attention_drop_trigger_values[len(other_counter.attention_drop_trigger_values):]
        return {
            "retrieve_count": self.retrieve - other_counter.retrieve, 
            "generate_count": self.generate - other_counter.generate,
            "hallucinated_count": self.hallucinated - other_counter.hallucinated, 
            "token_count": self.token - other_counter.token, 
            "sentence_count": self.sentence - other_counter.sentence,
            "trigger_token_indices": self.trigger_token_indices[len(other_counter.trigger_token_indices):],
            "attention_drop_max": max(new_drop_values) if new_drop_values else 0.0,
            "attention_drop_values": new_drop_values,
            "attention_drop_trigger_values": new_trigger_values,
        }

@dataclass
class GeneratorOutput:
    ended: bool
    empty: bool
    blocks: List[Block] = None
    merged_blocks: Block = None
    atten: Tensor = None
    max_atten: Tensor = None
    entropies: Tensor = None
    entropies_s1: Tensor = None
    entropies_s2: Tensor = None
    smooth_s2: Tensor = None
    mt_s2: Tensor = None
    fun_word: Tensor = None
    a_t_series: Tensor = None
    a_t_content_idx: List[int] = None
    @property
    def new_text(self):
        return self.blocks[-1].text
    @property
    def len_new_words(self):
        return self.blocks[-1].len_words
    
class Generator:
    def __init__(
        self,
        model_name_or_path: str,
        use_vllm: bool = False,
        vllm_gpu_memory_utilization: float = 0.25,
        vllm_max_model_len: int = 2048,
    ):
        self.use_vllm = use_vllm and VLLM_AVAILABLE
        logger.info(f"Loading model from {model_name_or_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

        # ---- vllm engine for fast autoregressive generation ----
        if self.use_vllm:
            logger.info(f"Initializing vLLM engine (gpu_mem={vllm_gpu_memory_utilization}, max_len={vllm_max_model_len})")
            self.vllm_engine = LLM(
                model=model_name_or_path,
                gpu_memory_utilization=vllm_gpu_memory_utilization,
                max_model_len=vllm_max_model_len,
                dtype="float16",
            )
        else:
            self.vllm_engine = None

        # ---- HF model for attention forward (eager attention, no flash/sdpa) ----
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            device_map="balanced",
            torch_dtype=torch.float16,
            attn_implementation="eager",
        )
        self.model: PreTrainedModel
        logger.info(f"device = {self.model.device}")
        # The space character is different in llama3 and llama2.
        self.space_token = "Ġ" if "llama-3" in model_name_or_path.lower() else "▁"
        self.tokenizer.pad_token = self.tokenizer.eos_token 
        self.tokens_cannot_merged = {
            self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode("0" + ch)[-1:])[0]
            for ch in string.whitespace + string.punctuation
        } | {self.space_token, self.tokenizer.bos_token, self.tokenizer.eos_token}

    def _vllm_generate_ids(self, prompt: str, max_new_tokens: int):
        """Use vllm engine for fast autoregressive generation.
        Returns (token_ids_list, decoded_text)."""
        sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_new_tokens,
            stop=["\n"],
        )
        outs = self.vllm_engine.generate([prompt], sampling_params, use_tqdm=False)
        out = outs[0].outputs[0]
        return list(out.token_ids), out.text

    # The model regenerates based on the retrieved documents.
    def simply_generate(
        self,
        input_text: str,
        max_length: int
    ) -> Tuple[bool, str]:
        '''
        return ended, new_text
        '''
        # ---- vllm path: no attention needed ----
        if self.use_vllm:
            new_token_ids_list, decoded_text = self._vllm_generate_ids(input_text, max_length)
            if len(new_token_ids_list) == 0 or decoded_text.strip() == "":
                logger.info("generate '' in simply_generate()!")
                return True, ""
            # Check for eos
            if new_token_ids_list[-1] == self.tokenizer.eos_token_id:
                return True, self.tokenizer.decode(new_token_ids_list[:-1], skip_special_tokens=True)
            return False, decoded_text

        # ---- original HF path ----
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(self.model.device) # (batch_size=1, input_length)
        input_length = input_ids.shape[1]
        output_ids = self.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_length,
        )[0, input_length:]
        
        # Handle stop_string="\n" manually for older transformers versions
        decoded_text = self.tokenizer.decode(output_ids)
        if "\n" in decoded_text:
            newline_idx = decoded_text.index("\n")
            decoded_text = decoded_text[:newline_idx]
            output_ids = torch.tensor(self.tokenizer.encode(decoded_text, add_special_tokens=False), device=self.model.device)
        
        if len(output_ids) == 0:
            logger.info("generate '' in simply_generate()!")
            return True, ""
        if output_ids[0] == self.tokenizer.bos_token_id:
            output_ids = output_ids[1:]
        if output_ids[-1] == self.tokenizer.eos_token_id:
            return True, self.tokenizer.decode(output_ids[:-1])
        return False, self.tokenizer.decode(output_ids)

    def tokenize(
        self,        
        text: str,
        is_start: bool = False 
    ):
        ids = self.tokenizer.encode(text) # List[int]
        tokens = self.tokenizer.convert_ids_to_tokens(ids)
        if not is_start and tokens[0] == self.tokenizer.bos_token:
            tokens = tokens[1:]
        return tokens
        
    def merge_tokens(
        self,
        tokens
    ) -> List[Tuple[int, int]]:
        range_ = []
        for i, t in enumerate(tokens):
            if i == 0 or t.startswith(self.space_token) \
                or tokens[i] in self.tokens_cannot_merged \
                or tokens[i-1] in self.tokens_cannot_merged:
                range_.append([i, i+1])
            else:
                range_[-1][1] += 1
        return range_

    def build_block(
        self,        
        text: str,
        is_start: bool = False 
    ) -> Block:
        tokens = self.tokenize(text, is_start=is_start)
        range_ = self.merge_tokens(tokens)
        return Block(text=text, tokens=tokens, range_=range_)

    def generate(
        self,
        input_texts: List[str], 
        max_length: int,
        ctx_block_indices: Optional[List[int]] = None,
    ) -> GeneratorOutput:
        blocks = []
        for text in input_texts:
            blocks.append(self.build_block(text, is_start=not blocks))

        # ===== Def-A: 记录 ctx 在 merged_blocks 中的 word 区间 =====
        if ctx_block_indices is None:
            ctx_block_indices = [0]
        word_offset = 0
        ctx_word_ranges = []
        for bi, blk in enumerate(blocks):
            blk_word_len = blk.len_words
            if bi in ctx_block_indices:
                ctx_word_ranges.append((word_offset, word_offset + blk_word_len))
            word_offset += blk_word_len
        # ===== Def-A 结束 =====

        input_tokens = sum([block.tokens for block in blocks], [])
        input_ids = torch.tensor([self.tokenizer.convert_tokens_to_ids(input_tokens)], device=self.model.device)
        input_len_tokens = len(input_tokens)

        # ---- Generation: vllm or HF ----
        if self.use_vllm:
            prompt_text = self.tokenizer.convert_tokens_to_string(input_tokens)
            new_token_ids_list, decoded_text = self._vllm_generate_ids(prompt_text, max_length)
            new_token_ids = torch.tensor(new_token_ids_list, dtype=torch.long, device=self.model.device)
            # Handle stop_string="\n" (vllm stop already handles this, but double-check)
            if "\n" in decoded_text:
                newline_idx = decoded_text.index("\n")
                decoded_text = decoded_text[:newline_idx]
                new_token_ids = torch.tensor(
                    self.tokenizer.encode(decoded_text, add_special_tokens=False),
                    dtype=torch.long, device=self.model.device,
                )
            sequences = torch.cat([input_ids, new_token_ids.unsqueeze(0)], dim=1)
        else:
            outputs = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=max_length,
                return_dict_in_generate=True,
                output_scores=True, 
            )
            new_token_ids = outputs.sequences[0, input_len_tokens:]
            decoded_text = self.tokenizer.decode(new_token_ids)
            if "\n" in decoded_text:
                newline_idx = decoded_text.index("\n")
                decoded_text = decoded_text[:newline_idx]
                new_token_ids = self.tokenizer.encode(decoded_text, add_special_tokens=False)
                new_token_ids = torch.tensor(new_token_ids, device=self.model.device)
                outputs.scores = outputs.scores[:len(new_token_ids)]
                outputs.sequences = torch.cat([input_ids, new_token_ids.unsqueeze(0)], dim=1)
            sequences = outputs.sequences

        if DEBUG:
            print("len_tokens:",len(new_token_ids))
        
        tokens = self.tokenizer.convert_ids_to_tokens(new_token_ids) # List[str]
        
        if (len(tokens)<=1):
            return GeneratorOutput(
                empty=True,
                ended=True,
                blocks=None,
                merged_blocks=None,
                atten=None,
                max_atten=None,
                entropies=None,
                entropies_s1=None, # First-order difference entropy
                entropies_s2=None, # Second-order difference entropy
                smooth_s2=None, # Second-order smoothed entropy
                fun_word=None,
                a_t_series=None,
                a_t_content_idx=None,
            )
        ended = (tokens[-1] == self.tokenizer.eos_token)
        if ended:
            tokens = tokens[:-1]
        text = self.tokenizer.convert_tokens_to_string(tokens)
        range_ = self.merge_tokens(tokens)
        new_block = Block(text=text, tokens=tokens, range_=range_)

        blocks.append(new_block)
        merged_blocks = merge_blocks(blocks)

        # Merged attention — hook 流式累加后半层 attention 用于 a_t
        num_layers = self.model.config.num_hidden_layers
        h0 = num_layers // 2
        mid_late_sum = [None]
        mid_late_cnt = [0]

        def _make_hook(layer_idx):
            def _h(module, args, output):
                if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
                    return
                a = output[1][0].mean(dim=0).detach().float()  # (seq, seq), 头平均
                if mid_late_sum[0] is None:
                    mid_late_sum[0] = a
                else:
                    mid_late_sum[0] = mid_late_sum[0] + a
                mid_late_cnt[0] += 1
            return _h

        handles = []
        layers = self.model.model.layers
        for i in range(h0, num_layers):
            handles.append(layers[i].self_attn.register_forward_hook(_make_hook(i)))

        with torch.no_grad():
            fwd_out = self.model(sequences, output_attentions=True)

        atten_last = fwd_out.attentions[-1][0][:, -new_block.len_tokens:, :]  # (num_heads, new_len_tokens, len_tokens)
        # Extract logits for entropy computation (shift: logits[t] predicts token[t+1])
        # Generated tokens start at input_len_tokens, so their logits are at input_len_tokens-1 : seq_len-1
        gen_logits = fwd_out.logits[0, input_len_tokens - 1 : sequences.shape[1] - 1, :]  # (num_new_tokens, vocab)
        for h in handles:
            h.remove()
        atten_mid_late = (mid_late_sum[0] / max(mid_late_cnt[0], 1))[-new_block.len_tokens:, :]  # (new_len_tokens, total_len_tokens)
        del fwd_out, mid_late_sum

        # 最后一层 attention word 聚合（DRAGIN 原路径）
        atten = atten_last
        atten = atten.mean(dim=0) 
        atten = torch.stack([atten[:, l:r].sum(dim=-1) for l, r in merged_blocks.range_], dim=-1) 
        atten = torch.stack([atten[l:r, :].mean(dim=-2) for l, r in range_], dim=-2)  

        # 后半层 attention word 聚合（给 a_t 用）
        atten_mid_late_words = torch.stack([atten_mid_late[:, l:r].sum(dim=-1) for l, r in merged_blocks.range_], dim=-1)
        atten_mid_late_words = torch.stack([atten_mid_late_words[l:r, :].mean(dim=-2) for l, r in range_], dim=-2)

        # ===== Def-A: a_t 计算（在归一化之前，避免 inplace 污染） =====
        a_t_series = compute_a_t_word_level(
            word_atten=atten_mid_late_words,
            ctx_word_ranges=ctx_word_ranges,
        )
        a_t_series = fill_nan_series(a_t_series)
        a_t_content_idx = filter_content_words(new_block, self.tokenizer, self.space_token)
        # ===== Def-A 结束 =====

        atten_to_new = atten[:, -new_block.len_words:] 
        atten_to_new /= atten.sum(dim=-1,keepdim=True) + 1e-10 
        max_atten, _ = atten_to_new.max(dim=1)

        # Entropy from HF forward logits (unified for both vllm and HF generation paths)
        probs = gen_logits.softmax(dim=-1)  # (num_new_tokens, vocab)
        token_entropies = (-probs * torch.log(probs + 1e-10)).sum(dim=-1)  # (num_new_tokens,)
        del gen_logits, probs
        entropies = torch.stack([token_entropies[l:r].max() for l, r in range_])

        func_words=[]   
        doc = nlp(new_block.text)
        real_words = set(token.text for token in doc if token.pos_ in
                         ['NOUN', 'ADJ', 'VERB', 'PROPN', 'NUM'])
        wl = 0
        wr = new_block.len_words
        for i in range(wl, wr):
            tl, tr = new_block.range_[i]
            word = self.tokenizer.convert_tokens_to_string(new_block.tokens[tl:tr])
            if not match(word, real_words):
                func_words.append(i)
                
        entropies_s1 = [{'key': i, 'val': torch.tensor(0, dtype=torch.float64)} for i in range(len(range_))]  # First-order difference entropy
        entropies_s2 = [{'key': i, 'val': torch.tensor(0, dtype=torch.float64)} for i in range(len(range_))]   # Second-order difference entropy
        smooth_s2 = [{'key': i, 'val': torch.tensor(0, dtype=torch.float64)} for i in range(len(range_))] # Smoothing second-order difference entropy
        mt_s2 = [{'key': i, 'val': torch.tensor(0, dtype=torch.float64)} for i in range(len(range_))]  # Dynamically smoothed second-order difference entropy
        fun_word = [{'key': i, 'val': torch.tensor(0, dtype=torch.float64)} for i in range(len(range_))]  # Content words
        for i, (l,r) in enumerate(range_[:]):
            word = self.tokenizer.convert_tokens_to_string(new_block.tokens[l:r])
            if i not in func_words:
                fun_word[i]['val'] = torch.tensor(1, dtype=torch.float64)
        for i, (l, r) in enumerate(range_[1:]): 
            word = self.tokenizer.convert_tokens_to_string(new_block.tokens[l:r])
            entropy = entropies[i+1].item()  
            if i+1 not in func_words:
                j = i
                while j >= 0:
                    if j not in func_words:
                        s1 = (entropies[i+1].to(torch.float64) - entropies[j].to(torch.float64))
                        entropies_s1[i+1]['val'] = s1
                        break
                    if j == 0:
                        break
                    else:
                        j -= 1
        for i, (l, r) in enumerate(range_[2:]): 
            word = self.tokenizer.convert_tokens_to_string(new_block.tokens[l:r])
            entropy = entropies[i+2].item() 
            if i+2 not in func_words: 
                j = i + 1
                while j >= 1:
                    if entropies_s1[j]['val'].item() != 0: 
                        s2 = (entropies_s1[i+2]['val'].to(torch.float64) - entropies_s1[j]['val'].to(torch.float64)) 
                        entropies_s2[i+2]['val'] = s2
                        break
                    if j == 1:
                        break
                    else:
                        j -= 1

        if DEBUG and len(range_) > 0:
            l, r = range_[0]
            word = self.tokenizer.convert_tokens_to_string(new_block.tokens[l:r])
            entropy = entropies[0].item()
            if 0 in func_words:
                print(f"word0: {word}", "function words")
            else:
                print(f"word0: {word}, entropy: {entropy}", "Content words")

        if DEBUG and len(range_) > 1:
            l, r = range_[1]
            word = self.tokenizer.convert_tokens_to_string(new_block.tokens[l:r])
            entropy = entropies[1].item()
            entropy_s1 = entropies_s1[1]['val'].item()
            if 1 in func_words:
                print(f"word1: {word}", "function words")
            elif 1 not in func_words and 0 in func_words:
                print(f"word1: {word}, entropy: {entropy}", "Content words")
            else:
                print(f"word1: {word}, entropy: {entropy}, First-order difference entropy: {entropy_s1}", "Content words")

        count_fun = 0
        sum_s2 = 0
        Mt_1 = torch.tensor(0, dtype=torch.float64) # Δ2H(t-1)
        for i, (l, r) in enumerate(range_[2:]):
            word = self.tokenizer.convert_tokens_to_string(new_block.tokens[l:r])
            if entropies_s2[i+2]['val'] != 0:
                count_fun +=1 
                sum_s2 += entropies_s2[i+2]['val'].item()
                s2_mean = sum_s2/count_fun # mean E
                w = torch.abs((Mt_1 - s2_mean)) /(torch.abs((entropies_s2[i+2]['val']-s2_mean)) + torch.abs((Mt_1 - s2_mean)))
                α = 0.9 + 0.1 * w
                Mt = α * entropies_s2[i+2]['val'] + (1-α) * Mt_1
                mt_s2[i+2]['val'] = Mt
                if DEBUG:
                    print(f"word{i+2}: {word}, entropy: {entropies[i+2].item()}, First-order difference entropy: {entropies_s1[i+2]['val'].item()}, Second-order difference entropy: {entropies_s2[i+2]['val'].item()}, Second difference entropy mean：{s2_mean}, Δ2Ht:{entropies_s2[i+2]['val']},Δ2H(t-1):{Mt_1}, Mt: {Mt}, w: {w} Content words")

                Mt_1 = entropies_s2[i+2]['val']
            elif entropies_s1[i+2]['val'].item() != 0:
                if DEBUG:
                    print(f"word{i+2}: {word}, entropy: {entropies[i+2].item()}, First-order difference entropy: {entropies_s1[i+2]['val'].item()}", "Content words")
            elif i+2 not in func_words:
                if DEBUG:
                    print(f"word{i+2}: {word}", "Content words")
            else:
                if DEBUG:
                    print(f"word{i+2}: {word}", "function words")
        return GeneratorOutput(
            empty = False,
            ended=ended,
            blocks=blocks,
            merged_blocks=merged_blocks,
            atten=atten,
            max_atten=max_atten,
            entropies=entropies,
            entropies_s1 = entropies_s1,
            entropies_s2 = entropies_s2,
            smooth_s2 = smooth_s2,
            mt_s2 = mt_s2,
            fun_word = fun_word,
            a_t_series = a_t_series,
            a_t_content_idx = a_t_content_idx,
        )

def join_if_nonempty(*li, sep=" "):
    return sep.join([s for s in li if len(s) > 0])

def match(word: str, real_words): 
    for real_word in real_words:
        if real_word in word: 
            return True
    return False

def get_top_sentence(text):
    prev = ""
    for sent in nlp(text).sents:
        prev += sent.text
        sent = sent.text.strip()
        if len(sent) > 0:
            return prev
    return ""

@dataclass
class CheckerOutput:
    
    hallucination: bool 
    curr_st: int = None  # The starting position of the hallucination sentence
    curr_en: int = None  # End of the hallucination sentence
    curr_thres: List[bool] = None

class ETC:
    def __init__(self, args):
        for k, v in args.__dict__.items():
            setattr(self, k, v)
        self.generator = Generator(
            model_name_or_path=self.model_name_or_path,
            use_vllm=getattr(self, 'use_vllm', False),
            vllm_gpu_memory_utilization=getattr(self, 'vllm_gpu_memory_utilization', 0.25),
            vllm_max_model_len=getattr(self, 'vllm_max_model_len', 2048),
        )
        self.tokenizer = self.generator.tokenizer
        self.model = self.generator.model
        self.model: PreTrainedModel
        self.retriever = BM25("wiki" if "es_index_name" not in args else self.es_index_name)
        self.counter = Counter()

    def _hallucination_check_attention_drop(
        self,
        outputs: GeneratorOutput,
        *,
        suppressed: bool = False,
    ) -> CheckerOutput:
        """基于 a_t 序列的 attention-drop 触发"""
        new_block = outputs.blocks[-1]
        a_t = outputs.a_t_series
        content_idx = outputs.a_t_content_idx

        if a_t is None or content_idx is None or len(content_idx) == 0:
            return CheckerOutput(hallucination=False)

        detector = AttentionDropDetector(
            delta=self.attention_drop_delta * RS_THRESHOLD_MULTIPLIER if suppressed else self.attention_drop_delta,
            warmup=getattr(self, "attention_drop_warmup", 2),
            use_prev_word=getattr(self, "attention_drop_use_prev_word", True),
            confirmations=RS_LATER_CONFIRMATIONS if suppressed else 1,
        )

        fired_word_idx = None
        running_max = None
        max_drop = 0.0
        trigger_drop = None
        for ci in content_idx:
            a_val = a_t[ci].item()
            if running_max is None:
                running_max = a_val
            else:
                drop = running_max - a_val
                max_drop = max(max_drop, float(drop))
                if a_val > running_max:
                    running_max = a_val
            fired = detector.update(a_val)
            if fired:
                trigger_drop = max_drop
                fired_word_idx = content_idx[detector.trigger_idx] \
                    if detector.trigger_idx is not None and detector.trigger_idx < len(content_idx) \
                    else ci
                break
        self.counter.add_attention_drop(max_drop=max_drop, trigger_drop=trigger_drop)

        if fired_word_idx is None:
            return CheckerOutput(hallucination=False)

        # 只标记触发位附近的内容词为 True，而非全部
        halluc_len = new_block.len_words - fired_word_idx
        curr_thres = torch.zeros(halluc_len, dtype=torch.bool)
        # 触发位在子段内的 0-based 位置
        trigger_local = 0
        window = 2
        for ci in content_idx:
            local = ci - fired_word_idx
            if 0 <= local < halluc_len and abs(local - trigger_local) <= window:
                curr_thres[local] = True

        return CheckerOutput(
            hallucination=True,
            curr_st=fired_word_idx,
            curr_en=new_block.len_words,
            curr_thres=curr_thres,
        )

    def generate_retrieve_qry(self, outputs: GeneratorOutput, check_info: CheckerOutput):
        ques_st = outputs.blocks[0].len_words + outputs.blocks[1].len_words  # The starting point of the question section
        ques_en = ques_st + outputs.blocks[2].len_words   # End of the question section

        question_words = []
        for i in range(ques_st, ques_en):
            tl, tr = outputs.merged_blocks.range_[i]
            word = self.tokenizer.convert_tokens_to_string(outputs.merged_blocks.tokens[tl:tr])
            question_words.append(word)

        if DEBUG:
            print("question", " ".join(question_words))

        text_st = ques_en + outputs.blocks[3].len_words  # Starting position of the answer section
        text_en = text_st + outputs.blocks[4].len_words + check_info.curr_st # End of answer section

        ques_atten = outputs.atten[check_info.curr_st:check_info.curr_en, ques_st:ques_en]  # Attention matrix of the illusion part of the problem
        text_atten = outputs.atten[check_info.curr_st:check_info.curr_en, text_st:text_en]  # Attention matrix of the hallucination part to the previously generated text

        if DEBUG:
            print("ques_atten.shape:",ques_atten.shape)
            print("text_atten.shape:",text_atten.shape)
            print(check_info.curr_thres.shape)
        
        ques_atten = ques_atten[check_info.curr_thres, :].sum(dim=0)
        text_atten = text_atten[check_info.curr_thres, :].sum(dim=0)

        doc = nlp(outputs.merged_blocks.text)
        real_words = set(token.text for token in doc if token.pos_ in 
            ['NOUN', 'ADJ', 'VERB', 'PROPN', 'NUM'])

        real_pairs = []
        for i in range(ques_st, ques_en):
            a = ques_atten[i - ques_st]
            tl, tr = outputs.merged_blocks.range_[i]
            word = self.tokenizer.convert_tokens_to_string(outputs.merged_blocks.tokens[tl:tr])
            if match(word, real_words):
                real_pairs.append((a, word, i)) 
        for i in range(text_st, text_en):
            a = text_atten[i - text_st]
            tl, tr = outputs.merged_blocks.range_[i]
            word = self.tokenizer.convert_tokens_to_string(outputs.merged_blocks.tokens[tl:tr])
            if match(word, real_words):
                real_pairs.append((a, word, i)) 
        
        if "retrieve_keep_top_k" in self.__dict__:
            top_k = min(self.retrieve_keep_top_k, len(real_pairs))
        elif "retrieve_keep_ratio" in self.__dict__:
            top_k = int(len(real_pairs) * self.retrieve_keep_ratio)

        real_pairs.sort(key=lambda x: -x[0])   
        real_pairs = real_pairs[:top_k]    # Filter the top_k elements
        real_pairs.sort(key=lambda x: x[2])   

        return " ".join([x[1] for x in real_pairs]) 

    def inference(self, question, demo, case):
        text = ""
        use_rs = getattr(self, "retrieval_suppression", False)
        sample_retrievals = 0
        accepted_since_retrieval = ""
        demo = "\n".join([d["case"] for d in demo]) 
        if DEBUG:
            print("Begin reasoning")
        while True:
            old_len = len(text)
            outputs = self.generator.generate(
                input_texts=[demo, "\nQuestion:", question, "\nAnswer:", text], 
                max_length=self.generate_max_length,
                ctx_block_indices=[0, 2],
            )
            # print("outputs:",outputs)
            if DEBUG:
                if outputs.empty==False :
                    print("Initial generation of new text", outputs.new_text, sep="\n")
                    if self.use_counter == True:
                        self.counter.add_generate(outputs.new_text, self.generator.tokenizer)
            if outputs.empty == True:
                if DEBUG:
                    print("If only blank characters are detected, the generation process will be interrupted.")
                break

            if not use_rs or sample_retrievals == 0:
                check_info = self._hallucination_check_attention_drop(outputs)
            else:
                check_info = CheckerOutput(hallucination=False)
                if sample_retrievals < RS_RETRIEVAL_CAP and accepted_since_retrieval:
                    accepted_block = self.generator.build_block(accepted_since_retrieval)
                    accepted_words = filter_content_words(
                        accepted_block, self.tokenizer, self.generator.space_token
                    )
                    if len(accepted_words) >= RS_MIN_ACCEPTED_CONTENT_WORDS:
                        check_info = self._hallucination_check_attention_drop(outputs, suppressed=True)
            if not check_info.hallucination:
                if DEBUG:
                    print("No hallucinations")
                accepted_text = outputs.new_text.strip()
                text = join_if_nonempty(text, accepted_text)
                if use_rs and 0 < sample_retrievals < RS_RETRIEVAL_CAP:
                    accepted_since_retrieval = join_if_nonempty(accepted_since_retrieval, accepted_text)
                if DEBUG:
                    print("Currently generated text", text, sep="\n")
                if outputs.ended or outputs.merged_blocks.len_tokens > self.generate_max_length:
                    if DEBUG:
                        if outputs.ended:
                            print("Terminator detected." if outputs.ended else "The text has reached its maximum length.")
                    break
            else:
                if DEBUG:
                    print("Hallucination detected. Preparing to retrieve information.")
                trigger_token_index = outputs.blocks[-1].range_[check_info.curr_st][0] + 1
                self.counter.add_trigger_token(trigger_token_index)
                retrieve_qry = self.generate_retrieve_qry(outputs, check_info)  
                if DEBUG:
                    print(f"retrieve_qry: {retrieve_qry}")
                docs = self.retriever(retrieve_qry, topk=self.retrieve_topk)   
                self.counter.retrieve += 1
                sample_retrievals += 1

                # 构造 retrieved 块
                retrieved_text = "\nContext:\n"
                for i, doc in enumerate(docs):
                    print(f"doc{i}:{doc}")
                    retrieved_text += f"[{i+1}] {doc}\n"
                retrieved_text += "Answer in the same format as before.\n"

                # 已生成的 answer 部分（从 hallucination 起点之前）
                prev_text = self.tokenizer.convert_tokens_to_string(
                    outputs.blocks[-2].tokens # text
                    + outputs.blocks[-1].tokens[:outputs.blocks[-1].range_[check_info.curr_st][0]] # ptext
                )
                text = prev_text

                # 组装新的 input_texts，Context 在 Question 前（与原始 prompt 一致）
                input_texts_v2 = [
                    demo,                          # 0: demo
                    retrieved_text,                # 1: 检索文档
                    "\nQuestion:",                 # 2
                    question,                      # 3: question
                    "\nAnswer:",                   # 4
                    prev_text,                     # 5: 已生成
                ]

                # Def-A: ctx = demo + question + (可选) retrieved
                ctx_block_indices = [0, 1, 3] if getattr(self, 'def_a_include_retrieved', True) else [0, 3]

                # 走完整 generate() 而非 simply_generate()
                new_outputs = self.generator.generate(
                    input_texts=input_texts_v2,
                    max_length=self.generate_max_length,
                    ctx_block_indices=ctx_block_indices,
                )

                # 修订B: empty 降级处理
                if new_outputs.empty:
                    if DEBUG:
                        print("Regeneration produced empty output, treating as ended.")
                    ended = True
                    new_texts = ""
                else:
                    ended = new_outputs.ended
                    new_texts = new_outputs.new_text

                if self.use_counter == True:
                    self.counter.add_generate(new_texts, self.generator.tokenizer)
                    self.counter.hallucinated += 1
                new_text = get_top_sentence(new_texts)
                accepted_since_retrieval = new_text.strip()
                text = join_if_nonempty(text, accepted_since_retrieval)
                if DEBUG:
                    print("Regenerate new text:", new_text, sep="\n")
                if DEBUG:
                    print("The text currently generated is:", text, sep="\n")
                if ended and len(new_text) >= len(new_texts.strip()):
                    if DEBUG:
                        print("Terminator detected.")
                    break
                if len(self.tokenizer.encode(text)) > self.generate_max_length:
                    if DEBUG:
                        print("The text has reached its maximum length.")
                    break
            if old_len >= len(text):
                logger.info("old_len >= len(text) !")
                break
        if DEBUG:
            print("finished", text, sep="\n")
        return text
