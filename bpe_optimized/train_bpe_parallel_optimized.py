# cs336_basics/train_bpe.py
from __future__ import annotations
import io
import os
import mmap
import tqdm
import heapq # Python 内置的 heapq 模块只支持小顶堆, 所以要做个 reverse
import regex as re
from collections import Counter, defaultdict 
from typing import Iterable, Tuple, BinaryIO
from multiprocessing import Pool, cpu_count
import json

# GPT-2's pre-tokenization regex
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_RX = re.compile(PAT)

def _bytes_to_tuple(b: bytes) -> tuple[bytes, ...]:
    return tuple(bytes([x]) for x in b)
    # # b"low" -> (b"l", b"o", b"w") <- this is the basic unit for BPE

def _count_from_text(text: str) -> dict[tuple[bytes, ...], int]:
    """
    Given a text chunk (without special tokens), perform GPT-2 pre-tokenization 
    and return counts of byte tuples (e.g. (b"l", b"o", b"w"))
    """
    counts: dict[tuple[bytes, ...], int] = defaultdict(int) # defaultdict automatically creates default values when accessing non-existent keys (e.g. int's default is 0)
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
    Read [start, end) bytes from the file; strip the leading special token if present and start > 0,
    then split the chunk text by all special tokens, discard them, and perform pre-tokenization counting.
    
    args:
        input_path: input file path
        start: chunk start byte offset
        end: chunk end byte offset
        split_special: special token bytes used for splitting chunks (e.g. b"<|endoftext|>")
        all_specials: tuple of all special token bytes (e.g. (b"<|endoftext|>", b"<|pad|>"))
        
    returns:
        dict[tuple[bytes, ...], int]
    """
    input_path, start, end, split_special, all_specials = args
    with open(input_path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)

    # Non-initial chunk: if it starts with the split special token, strip it to avoid counting
    if start > 0 and data.startswith(split_special):
        data = data[len(split_special):]

    text = data.decode("utf-8", errors="replace")

    # special tokens may also appear inside the chunk. Need to split and discard them again.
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
    Use find_chunk_boundaries based on a split_special_token to perform parallel pre-tokenization counting.
    Note: This function assumes that special_tokens contains at least one special token for splitting eg <|endoftext|>.

    args:
        input_path: path to input file
        special_tokens: list of special tokens (at least one for splitting)
        num_workers: number of parallel workers (default uses cpu_count)
        
    returns:
        dict[tuple[bytes, ...], int], keys are byte tuples of pre-tokens e.g. (b"l", b"o", b"w"), values are frequencies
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

    nproc = min(len(tasks), num_workers)
    merged: dict[tuple[bytes, ...], int] = defaultdict(int)
    with Pool(processes=nproc) as pool:
        for part in pool.imap_unordered(_worker_count_chunk, tasks, chunksize=1):
            for k, v in part.items():
                merged[k] += v
    return merged

# The optimized training function (reduced 19 hrs of training time to 7 seconds)
def train_bpe_parallel(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_workers: int | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train byte-level BPE; returns (vocab, merges)"""
    assert vocab_size > 0

    # pre-tokenize and count frequencies in parallel
    tok_counts: dict[tuple[bytes, ...], int] = _pretoken_counts_parallel(
        input_path=input_path, special_tokens=special_tokens, num_workers=num_workers
    )
    
    # filter out low-frequency tokens
    tok_counts = {k: v for k, v in tok_counts.items() if v >= 2}

    ### performance optimization 1
    unique_word_tuples = list(tok_counts.keys())
    word_counts = [tok_counts[w] for w in unique_word_tuples]
    unique_words = [list(tup) for tup in unique_word_tuples]
    
    # Count initial pair frequencies (pairs) and build inverted index (pair_to_word_indices)
    pairs = defaultdict(int)
    pair_to_word_indices = defaultdict(set) # pair -> set of word indices containing this pair

    for idx, word in enumerate(unique_words):
        for i in range(len(word) - 1):
            pair = (word[i], word[i+1]) 
            pairs[pair] += word_counts[idx] # frequency of each byte pair
            pair_to_word_indices[pair].add(idx)
    
    # Initialize heap with (-freq, pair)
    heap = [(-freq, pair) for pair, freq in pairs.items()]
    heapq.heapify(heap)

    merges: list[tuple[bytes, bytes]] = []
    num_specials = len(special_tokens)
    max_merges = max(0, vocab_size - num_specials - 256)

    for _ in tqdm.tqdm(range(max_merges)):

        while heap:
            neg_freq, best_pair = heapq.heappop(heap)
            current_freq = pairs.get(best_pair, 0)

            # Lazy update check: if the frequency popped from the heap doesn't match the current frequency in pairs,
            # it means this data is outdated, so discard it and take the next one
            if -neg_freq == current_freq and current_freq > 0:
                break

        else:
            break
        
        # This best_pair is the one we want to merge
        merges.append(best_pair)

        ### performance optimization 2: local update (the hardest part)
        # we cannot use `_apply_merge_once` to scan the entire dataset anymore; Should use pair_to_word_indices[best_pair] to only find the affected words

        ## 可以先思考：当我们将单词中的 (a, b) 合并为 ab 时，
        # 1. 哪些旧的 pair 频率会减少？ -> 在合并 (a, b) 之前，识别出受影响的相邻 pair（比如 x, a 和 b, y），并将它们的全局频率减去
        # 2. 哪些新的 pair 频率会增加？ -> 合并成 ab 后，识别出新产生的 pair（比如 x, ab 和 ab, y），并将它们的全局频率加上
        # 3. 更新索引与堆：将新频率推入堆中。

        a, b = best_pair
        ab = a + b

        affected_indices = pair_to_word_indices[best_pair]
        pair_to_word_indices[best_pair] = set() # 清空

        for idx in affected_indices:
            word = unique_words[idx]
            count = word_counts[idx]

            # Find all occurrences of best_pair in this word
            i = 0
            new_word = []
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i+1] == b:
                    # Found a pair to merge

                    # [A] Handle the affected left pair (x, a) -> (x, ab)
                    if i > 0:
                        prev_pair = (word[i-1], a)
                        # Decrease frequency of old pair
                        if prev_pair not in pairs:
                            pairs[prev_pair] = 0
                        pairs[prev_pair] -= count
                        # Increase frequency of new pair
                        new_prev_pair = (word[i-1], ab)
                        if new_prev_pair not in pairs:
                            pairs[new_prev_pair] = 0 # Avoid KeyError
                        pairs[new_prev_pair] += count
                        # Record the index position of the new pair
                        pair_to_word_indices[new_prev_pair].add(idx)
                        # Only push to heap if the new frequency increased
                        heapq.heappush(heap, (-pairs[new_prev_pair], new_prev_pair))
                    
                    # [B] Handle the affected right pair (b, y) -> (ab, y) 
                    # Note: This currently does not handle the case where y is also a, and the next pair is (a, b)
                    if i < len(word) - 2:
                        next_pair = (word[i+1], word[i+2])
                        if next_pair not in pairs:
                            pairs[next_pair] = 0
                        pairs[next_pair] -= count

                        new_next_pair = (ab, word[i+2])
                        if new_next_pair not in pairs:
                            pairs[new_next_pair] = 0 # Avoid KeyError
                        pairs[new_next_pair] += count
                        pair_to_word_indices[new_next_pair].add(idx)
                        heapq.heappush(heap, (-pairs[new_next_pair], new_next_pair))
                    
                    new_word.append(ab)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1

            # Replace the old word with the merged new_word
            unique_words[idx] = new_word
        
        # Finally, set the frequency of best_pair to zero (since it has been fully merged)
        pairs[best_pair] = 0


        # Cleanup: memory management
        if (_ + 1) % 1000 == 0:

            # Clean up pairs with frequency 0 to prevent the pairs dictionary from growing indefinitely
            active_pairs = {p for p, v in pairs.items() if v > 0}

            # Clean up the index dictionary, keeping only those pairs with frequency greater than 0
            old_indices_keys = list(pair_to_word_indices.keys())
            for p in old_indices_keys:
                if p not in active_pairs:
                    del pair_to_word_indices[p]
            
            # Also clean up the pairs dictionary itself
            pairs = {p: pairs[p] for p in active_pairs}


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
