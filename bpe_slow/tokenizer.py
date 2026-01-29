"""
A Tokenizer class that, given a vocabulary and a list of merges, 
encodes text into integer IDs and decodes integer IDs into text.
Also support user-provided special tokens (appending them to the vocabulary if they aren’t already there).
"""
import regex as re
from train_bpe_parallel import _bytes_to_tuple
from typing import Iterable, Iterator
from collections import defaultdict # must
import json
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_RX = re.compile(PAT)

class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None=None):
        """
        Construct a tokenizer from a given vocabulary, 
        list of merges, and (optionally) a list of special tokens.
        """
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.special_token_to_id: dict[str, int] = {}
        if self.special_tokens:
            for tok in self.special_tokens:
                tok_bytes = tok.encode("utf-8")
                # 看看在 vocab 里有没有这个 token
                found_ids = [i for i, b in self.vocab.items() if b == tok_bytes]
                if found_ids:
                    tid = found_ids[0]
                else:
                    # 如果 vocab 里没有，就 append 一个新 id
                    new_id = max(self.vocab.keys()) + 1
                    self.vocab[new_id] = tok_bytes
                    tid = new_id
                self.special_token_to_id[tok] = tid

    @classmethod 
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None=None):
        """
        Class method that constructs and return a Tokenizer from a serialized vocabulary and list of merges
        and (optionally) a list of special tokens.
        """
        with open(vocab_filepath, 'r', encoding='utf-8') as f:
            vocab_json = json.load(f)
        vocab = {
            int(idx_str): token_str.encode("latin1")
            for idx_str, token_str in vocab_json.items()
        }

        with open(merges_filepath, 'r', encoding='utf-8') as f:
            merges_json = json.load(f)
        merges = [
            (pair[0].encode("utf-8"), pair[1].encode("utf-8"))
            for pair in merges_json
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        ]

        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        """
        Encode a string of text into a list of integer token IDs.
        """
        reverted_vocab = {v: k for k, v in self.vocab.items()}
        
        token_ids: list[int] = []
        for is_special, seg in _split_on_special_keep(text, self.special_tokens):
            if is_special:
                # 直接插入 special token 的 id
                tid = self.special_token_to_id[seg]
                token_ids.append(tid)
            else:
                pre_tokens = _pretokenize(seg, special_tokens=[])
                for pre_token_tuple in pre_tokens:
                    encoded_ids_for_pre_token = bpe_encode_pre_token(
                        pre_token_tuple, self.merges, reverted_vocab
                    )
                    token_ids.extend(encoded_ids_for_pre_token)

        return token_ids
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        Encode an iterable of strings into an iterable of integer token IDs (a generator).
        Required for memory-eﬀicient tokenization of large files.
        """
        for text in iterable:
            token_ids = self.encode(text)
            yield from token_ids

    def decode(self, ids: list[int]) -> str:
        """
        Decode a list of integer token IDs into text.
        """
        byte_stream = b"".join(self.vocab[id] for id in ids)
        return byte_stream.decode('utf-8', errors="replace") # error会变成“�“

def consecutive_pairs(tokens: list[bytes]) -> dict[tuple[bytes, bytes], int]:
    return {(a, b): i for i, (a, b) in enumerate(zip(tokens, tokens[1:]))}

def apply_merge_step(pretoken_element: list[bytes], merge_pair: tuple[bytes, bytes]):
    """
    Try apply a single merge rule to a list of tokens (i.e. an element of pre-token list).
    
    args:
        pretoken_element: list[bytes]，the pre-token list needed to merge e.g. [b"l", b"o", b"w"]
        merge_pair: tuple[bytes, bytes]，the current merge rule e.g. (b"l", b"o")
        
    returns:
        tuple[list[bytes], bool]
    """
    p1, p2 = merge_pair
    merged_token = p1 + p2

    new_tokens: list[bytes] = []
    i = 0
    merged_this_step = False
    while i < len(pretoken_element):
        if i + 1 < len(pretoken_element) and pretoken_element[i] == p1 and pretoken_element[i+1] == p2:
            new_tokens.append(merged_token) 
            i += 2 
            merged_this_step = True
            new_tokens.extend(pretoken_element[i:])
            break
        else:
            new_tokens.append(pretoken_element[i])
            i += 1
    return new_tokens, merged_this_step

def bpe_encode_pre_token(pre_token_bytes_tuple: tuple[bytes, ...], merges, reverted_vocab_map):
    """
    Apply BPE merge to a given pre-token list (bytes tuple),
    and retrun the encoded ids of the pre-token.
    """
    current_tokens = list(pre_token_bytes_tuple)   

    while True:
        applied_any_merge_in_this_pass = False
        
        for merge_pair in merges:
            # try to apply current `merge_pair` rule
            temp_tokens, merged = apply_merge_step(current_tokens, merge_pair)
            if merged:
                current_tokens = temp_tokens
                applied_any_merge_in_this_pass = True
                break
        
        if not applied_any_merge_in_this_pass:
            break

    encoded_ids = [reverted_vocab_map[token] for token in current_tokens]
    return encoded_ids

def _split_on_special_keep(text: str, special_tokens: list[str]):
    """
    Return a sequence (is_special, segment)：
    - is_special = True  means the segment is a special token
    - is_special = False means the segment is normal text
    """
    if not special_tokens:
        yield False, text
        return

    sorted_specials = sorted(special_tokens, key=len, reverse=True)
    pat = "(" + "|".join(re.escape(tok) for tok in sorted_specials) + ")"

    for seg in re.split(pat, text):
        if not seg:
            continue
        if seg in special_tokens:
            yield True, seg
        else:
            yield False, seg

# must keep this for `_pretokenize` function
def _split_on_special(text: str, special_tokens: list[str]) -> Iterable[str]:
    """
    按 special_tokens 切开 text，返回被分隔符分割后的所有子字符串。
    Args:
        text: 输入文本
        special_tokens: 特殊 token 列表
    
    Returns:
        A generator of all substrings split by the special tokens.
    """
    if not special_tokens:
        yield text
        return
    
    # Use re.split to split by special tokens; escape to prevent special characters in tokens (escape to literal meaning)
    pat = "|".join(re.escape(tok) for tok in special_tokens) 
    for seg in re.split(pat, text): # re.split(pat, text) splits the text using these special tokens as delimiters, returning all substrings split by the delimiters.
        if seg: # Avoid empty strings caused by consecutive delimiters.
            yield seg # lazy generation, generator, does not occupy memory

def _pretokenize(text: str, special_tokens: list[str]) -> list[tuple[bytes, ...]]:
    """
    Pre-tokenize the input text into a list of byte tuples.
    """
    pre_tokens: list[tuple[bytes, ...]] = []

    for chunk in _split_on_special(text, special_tokens):
        for m in _RX.finditer(chunk):
            bs = m.group(0).encode("utf-8")
            if not bs:
                continue
            tup = _bytes_to_tuple(bs) # Convert each token to a byte tuple
            pre_tokens.append(tup)
    return pre_tokens
