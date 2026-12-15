# Copyright (C) QMoE.2023 Elias Frantar (elias.frantar@ist.ac.at)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#         http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import argparse
import copy
import heapq
import numpy as np
import os
import time
import torch
import torch.nn as nn
import transformers



def setup():
  COUNT = 2 ** 16 # dictionary size
  ZEROS = .885 # probability of sampling 0

  probs = [ZEROS] + [(1 - ZEROS) / 2] * 2

  # Generate pairs and corresponding probabilities
  probs1 = []
  def gen(prob, count):
    if count == 0:
      probs1.append(prob)
    else:
      for i in range(len(probs)):
        gen(prob * probs[i], count - 1)
  gen(1., 2)
  probs = probs1

  res = []

  # Generate maximum probability sequences for dictionary
  pq = [(-1., [])]
  while len(res) < COUNT:
    top = heapq.heappop(pq)
    if top[0] != -1.:
      res.append(top)
    if len(top[1]) == 14:
      continue
    for i in range(len(probs)):
      heapq.heappush(pq, (top[0] * probs[i], top[1] + [i]))

  # Encode dictionary data in QMoE table format
  dec = np.zeros(2 * COUNT, dtype=np.uint32)
  for i in range(COUNT):
    for j, r in enumerate(res[i][1][:7]):
      dec[2 * i + 0] |= (r  % 3) << (4 * j + 0)
      dec[2 * i + 0] |= (r // 3) << (4 * j + 2)
    dec[2 * i + 0] <<= 4
    dec[2 * i + 0] |= len(res[i][1])
    for j, r in enumerate(res[i][1][7:]):
      dec[2 * i + 1] |= (r  % 3) << (4 * j + 0)
      dec[2 * i + 1] |= (r // 3) << (4 * j + 2)
    dec[2 * i + 1] <<= 4
    dec[2 * i + 1] |= len(res[i][1])
  dec = dec.astype(np.int32)

  def trie_add(trie, seq, idx, i=0):
    if i == len(seq):
      trie[-1] = idx
    else:
      trie[seq[i]] = trie_add(trie.get(seq[i], {}), seq, idx, i + 1)
    return trie

  # Build dictionary trie for encoding
  trie = {}
  for i, r in enumerate(res):
    trie = trie_add(trie, r[1], i)

  trie_arr = [[-1] * len(probs) for _ in range(COUNT + 1)]

  def make_trie_arr(trie):
    idx = trie.get(-1, COUNT)
    for i in trie:
      if i != -1:
        trie_arr[idx][i] = trie[i][-1]
        make_trie_arr(trie[i])

  # Turn trie into an array to use in the encoding CUDA kernel
  make_trie_arr(trie)
  trie_arr = np.array(trie_arr, dtype=np.int32)

  dec = torch.from_numpy(dec)
  trie_arr = torch.from_numpy(trie_arr)

  return dec, trie_arr
