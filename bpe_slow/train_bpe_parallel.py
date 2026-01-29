from __future__ import annotations
import io
import os
import mmap
import tqdm
import regex as re
from collections import Counter, defaultdict 
from typing import Iterable, Tuple, BinaryIO 
from multiprocessing import Pool, cpu_count
import json

# GPT-2's regex pre-tokenization pattern
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_RX = re.compile(PAT)

def _bytes_to_tuple(b: bytes) -> tuple[bytes, ...]:
    return tuple(bytes([x]) for x in b)
    # # b"low" -> (b"l", b"o", b"w") <- 这是 BPE 算法操作的基本单元

def _count_from_text(text: str) -> dict[tuple[bytes, ...], int]:
    """
    Given a text chunk (without special tokens), 
    perform GPT-2 pre-tokenization and return counts of byte tuples (e.g. (b"l", b"o", b"w"))
    """
    counts: dict[tuple[bytes, ...], int] = defaultdict(int)
    for m in _RX.finditer(text): 
        bs = m.group(0).encode("utf-8")
        if not bs:
            continue
        counts[_bytes_to_tuple(bs)] += 1
    return counts

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def _worker_count_chunk(args: Tuple[str, int, int, bytes, tuple[str, ...]]) -> dict[tuple[bytes, ...], int]:
    """
    Read the byte range [start, end) of the file; strip the special token at the start of the chunk (if present and start>0),
    then split the chunk text by all special tokens again and discard them, then perform pre-tokenization counting.
    
    args:
        input_path: input file path
        start: chunk start byte location
        end: chunk end byte location
        split_special: special token byte string used for splitting chunks (e.g. b"<|endoftext|>")
        all_specials: tuple of all special token byte strings (e.g. (b"<|endoftext|>", b"<|pad|>"))
        
    returns:
        dict[tuple[bytes, ...], int],
        - keys are pre-token byte tuples e.g. (b"l", b"o", b"w")
        - values are counts
    """
    input_path, start, end, split_special, all_specials = args
    with open(input_path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)

    # Non-initial chunk: if it starts with the split special token, strip it to avoid counting
    if start > 0 and data.startswith(split_special):
        data = data[len(split_special):]

    text = data.decode("utf-8", errors="replace")

    if all_specials:
        pat = re.compile("|".join(re.escape(s) for s in all_specials))
        parts = pat.split(text)
    else:
        parts = [text]

    counts: dict[tuple[bytes, ...], int] = defaultdict(int)
    for seg in parts:
        if not seg:
            continue
        seg_counts = _count_from_text(seg)
        for k, v in seg_counts.items():
            counts[k] += v
    return counts

def _pretoken_counts_parallel(
    input_path: str | os.PathLike,
    special_tokens: list[str],
    num_workers: int | None = None,
) -> dict[tuple[bytes, ...], int]:
    """
    Perform pre-tokenization counting in parallel over the input file.

    args:
        input_path: input file path
        special_tokens: list of special tokens (at least include one for splitting)
        num_workers: number of parallel workers (uses cpu_count by default)
        
    returns:
        dict[tuple[bytes, ...], int]
    """
    all_specials = tuple(special_tokens)
    if not special_tokens:
        with open(input_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        return _count_from_text(text)

    split_special = special_tokens[0].encode("utf-8")

    with open(input_path, "rb") as fb:
        boundaries = find_chunk_boundaries(fb, desired_num_chunks=(num_workers or cpu_count()), split_special_token=split_special)

    tasks: list[Tuple[str, int, int, bytes, tuple[str, ...]]] = []
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        if s == e:
            continue
        tasks.append((str(input_path), s, e, split_special, all_specials))

    if not tasks:
        return {}

    if num_workers is None or num_workers <= 1:
        merged: dict[tuple[bytes, ...], int] = defaultdict(int)
        for t in tasks:
            part = _worker_count_chunk(t)
            for k, v in part.items():
                merged[k] += v
        return merged

    # Parallel execution
    nproc = min(len(tasks), num_workers)
    merged: dict[tuple[bytes, ...], int] = defaultdict(int)
    with Pool(processes=nproc) as pool:
        for part in pool.imap_unordered(_worker_count_chunk, tasks, chunksize=1):
            for k, v in part.items():
                merged[k] += v
    return merged

def _count_pairs(tok_counts: dict[tuple[bytes, ...], int]) -> Counter[tuple[bytes, bytes]]:
    """
    Count the frequency of all token pairs (consecutive) in tok_counts.
    
    args:
        tok_counts: dict[tuple[bytes, ...], int], keys are pre-token byte tuples e.g. (b"l", b"o", b"w"), values are counts
        
    returns:
        Counter[tuple[bytes, bytes]], keys are token pairs e.g. (b"l", b"o"), values are frequencies
    """
    pair_counter: Counter[tuple[bytes, bytes]] = Counter()
    for tup, count in tok_counts.items():
        if count <= 0 or len(tup) < 2:
            continue
        for a, b in zip(tup, tup[1:]):
            pair_counter[(a, b)] += count
    return pair_counter

def _apply_merge_once(
    tok_counts: dict[tuple[bytes, ...], int],
    merge_pair: tuple[bytes, bytes],
) -> dict[tuple[bytes, ...], int]:
    """
    Merge all occurrences of merge_pair in tok_counts and return new counts.
    
    args:
        tok_counts: dict[tuple[bytes, ...], int], keys are pre-token byte tuples e.g. (b"l", b"o", b"w"), values are counts
        merge_pair: tuple[bytes, bytes], token pair to merge e.g. (b"l", b"o")
        
    returns:
        dict[tuple[bytes, ...], int], merged counts, same format as tok_counts
    """
    a, b = merge_pair
    ab = a + b
    new_counts: dict[tuple[bytes, ...], int] = defaultdict(int)

    # This is the core of BPE merge operation
    for tup, count in tok_counts.items():
        if len(tup) < 2:
            new_counts[tup] += count
            continue
        i = 0
        out: list[bytes] = []
        L = len(tup)
        while i < L:
            if i < L - 1 and tup[i] == a and tup[i + 1] == b:
                out.append(ab)
                i += 2 # Skip the next one as it's merged
            else:
                out.append(tup[i])
                i += 1
        new_counts[tuple(out)] += count
    return new_counts

def train_bpe_parallel(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_workers: int | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train byte-level BPE; returns (vocab, merges)
    - Pre-token counts use parallelism (if num_workers>1 and special tokens provided)
    - Merge phase runs serially (because parallel merging introduces extra synchronization costs)
    
    args:
        input_path: path to training data
        vocab_size: target vocab size (including special tokens)
        special_tokens: list of special tokens (at least one for splitting)
        num_workers: number of parallel processes (default uses cpu_count)
        
    returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]] ie (vocab, merges)
    """
    assert vocab_size > 0

    # Pre-token counts (parallel/serial auto-select)
    tok_counts: dict[tuple[bytes, ...], int] = _pretoken_counts_parallel(
        input_path=input_path, special_tokens=special_tokens, num_workers=num_workers
    )
    
    tok_counts = {k: v for k, v in tok_counts.items() if v >= 5}

    merges: list[tuple[bytes, bytes]] = []
    num_specials = len(special_tokens)
    max_merges = max(0, vocab_size - num_specials - 256)

    for _ in tqdm.tqdm(range(max_merges)):
        pair_counter = _count_pairs(tok_counts)
        if not pair_counter:
            break
        max_freq = max(pair_counter.values())
        candidates = [p for p, cnt in pair_counter.items() if cnt == max_freq]
        best_pair = max(candidates)  # Tie-break by byte order
        tok_counts = _apply_merge_once(tok_counts, best_pair) # New tokens completely replace old ones
        merges.append(best_pair)

    # 所以最终的词表是什么？
    # 它会记录下从最低级两两字节合并，一步一步merge到最大token单位的全部merges
    # 再加上它会额外给词表里加入special tokens和最基础 byte tokens
    # 所以最终词表就是 [基础256 bytes], [all special tokens], [1级的 merged tokens (两个characters)], [2级的merged tokens (3个或4个chars), ... [最大的merged tokens] 这样.
    ##

    # make vocab
    vocab: dict[int, bytes] = {}
    idx = 0
    for s in special_tokens:
        vocab[idx] = s.encode("utf-8")
        idx += 1
    for b in range(256):
        vocab[idx] = bytes([b])
        idx += 1
    seen = set(vocab.values())
    for a, b in merges:
        ab = a + b
        if ab not in seen:
            vocab[idx] = ab
            idx += 1
            seen.add(ab)
        if idx >= vocab_size:
            break

    return vocab, merges
