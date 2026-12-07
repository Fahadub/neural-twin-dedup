"""expA_patchscopes_and_calib.py
Runs on Vast.ai A40 (46 GB VRAM) in ONE load of untouched Qwen/Qwen3.8-27B (4-bit NF4, bf16 compute):
  1) FULL 64-LAYER PATCHSCOPES + LOGIT LENS DEPTH MAP (L0 -> L63) across 6 bilingual/code/math prompts
  2) INTERIOR-LAYER NEURON-TO-TEXT PATCHSCOPES (L4, L12, L20, L28, L36, L44, L54, L63) + Twin Concept Check
  3) EXACT 64-LAYER MLP ACTIVATION CALIBRATION (calib_mlp_stats.pt) for Activation-Guided Twin Pruning
  4) TEACHER SELF-DISTILLATION CORPUS (160 diverse prompts, 100% DISJOINT from held-out 5-pillar benchmark!)
"""
import os, sys, json, time, math, gc
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

MODEL_DIR = os.environ.get("QWEN27B_HF_DIR", "./models/Qwen3.8-27B")
OUT_DIR = os.environ.get("OUT_DIR", "./artifacts")
os.makedirs(OUT_DIR, exist_ok=True)


def get_lm_components(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
    elif hasattr(model, "language_model"):
        lm = model.language_model
    else:
        lm = model.model
    return lm, lm.layers, lm.norm, model.lm_head


def load_down_proj_bf16(layer_idx):
    with open(os.path.join(MODEL_DIR, "model.safetensors.index.json")) as f:
        wmap = json.load(f)["weight_map"]
    key = f"model.language_model.layers.{layer_idx}.mlp.down_proj.weight"
    shard = os.path.join(MODEL_DIR, wmap[key])
    with safe_open(shard, framework="pt", device="cpu") as sf:
        W = sf.get_tensor(key).float()  # (5120, 17408)
    return W


def load_mlp_bf16(layer_idx):
    with open(os.path.join(MODEL_DIR, "model.safetensors.index.json")) as f:
        wmap = json.load(f)["weight_map"]
    out = {}
    for part in ("gate_proj", "up_proj", "down_proj"):
        key = f"model.language_model.layers.{layer_idx}.mlp.{part}.weight"
        shard = os.path.join(MODEL_DIR, wmap[key])
        with safe_open(shard, framework="pt", device="cpu") as sf:
            out[part] = sf.get_tensor(key).float()
    return out


# =============================================================================
# 100% DISJOINT CALIBRATION & TEACHER DISTILLATION PROMPTS
# (ZERO overlap with held-out 5-pillar benchmark: merge_intervals, is_valid_brackets,
#  binary_search, 17*24+85-19, 180km/60, x+y=25, gravity, RAM/SSD, Paris/Tokyo/Au/Mercury/
#  Riyadh/Cairo/Jupiter/H2O, fibonacci/two_sum/flatten_list/is_palindrome!)
# =============================================================================
TEACHER_PROMPTS = [
    # --- 60 PYTHON CODING & ALGORITHMS (100% disjoint from held-out benchmark!) ---
    "Write ONLY a clean Python function `rotate_matrix_90(matrix)` that rotates an N x N 2D matrix 90 degrees clockwise and returns it. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `group_anagrams(words)` that groups strings that are anagrams of each other into lists. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `longest_unique_substring(s)` that returns the length of the longest substring without repeating characters. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `max_subarray_sum(nums)` using Kadane's algorithm to return the maximum contiguous subarray sum. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `run_length_encode(s)` that compresses a string like 'aaabbc' into 'a3b2c1'. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `run_length_decode(s)` that expands 'a3b2c1' back into 'aaabbc'. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `top_k_frequent(nums, k)` that returns the k most frequent integers in nums. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `spiral_order(matrix)` that returns all elements of an m x n matrix in spiral order. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `product_except_self(nums)` returning a list where output[i] is the product of all elements except nums[i] without division. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `min_coins(coins, amount)` using dynamic programming to return the fewest coins needed to make amount, or -1 if impossible. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `edit_distance(a, b)` returning the Levenshtein edit distance between strings a and b. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `longest_common_prefix(strs)` returning the longest common prefix among a list of strings. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `roman_to_int(s)` that converts a Roman numeral string to an integer. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `int_to_roman(num)` that converts an integer 1..3999 to a Roman numeral string. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `is_prime(n)` that efficiently checks whether integer n is prime. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `sieve_primes(limit)` returning a sorted list of all prime numbers <= limit. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `gcd_list(nums)` returning the greatest common divisor of a non-empty list of positive integers. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `transpose_matrix(mat)` returning the transpose of a 2D list. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `word_frequency(text)` that counts case-insensitive word occurrences ignoring punctuation and returns a dict. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `chunk_list(items, size)` splitting items into consecutive chunks of length size. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `remove_duplicates_preserve_order(items)` returning unique elements while preserving first-seen order. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `caesar_cipher(text, shift)` shifting ASCII letters by shift while preserving case and non-letters. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `bfs_shortest_path(graph, start, goal)` returning the shortest path as a list of nodes in an unweighted adjacency dict, or None. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `has_cycle_directed(graph)` detecting whether a directed graph adjacency dict has a cycle. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `topological_sort(graph)` returning a valid topological ordering of a DAG adjacency dict. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `merge_sorted_lists(a, b)` merging two already-sorted lists into one sorted list in O(n+m) time. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `kth_largest(nums, k)` returning the kth largest element in nums. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `count_islands(grid)` counting connected components of '1's in a 2D grid of '0' and '1'. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `eval_rpn(tokens)` evaluating a Reverse Polish Notation expression list of strings. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `lru_cache_class()` defining a clean class `LRUCache(capacity)` with `get(key)` and `put(key, value)` in O(1). Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `longest_increasing_subsequence(nums)` returning the length of the strictly longest increasing subsequence. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `knapsack_01(weights, values, capacity)` returning the maximum value achievable in a 0/1 knapsack. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `valid_sudoku(board)` checking whether a partially filled 9x9 Sudoku board is valid. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `find_peak_element(nums)` returning the index of any peak element in O(log n). Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `majority_element(nums)` using Boyer-Moore voting to find the element appearing more than n/2 times. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `move_zeroes(nums)` returning a list with all zeroes moved to the end preserving order of non-zero elements. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `title_case_smart(s)` capitalizing words except minor words ('a','an','the','in','of','and') unless first word. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `deep_merge_dicts(d1, d2)` recursively merging two dictionaries without mutating inputs. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `parse_query_string(qs)` parsing 'a=1&b=2&a=3' into a dictionary mapping keys to values or lists. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `moving_average(nums, window)` returning the sliding window averages as floats. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `validate_ipv4(ip)` returning True if ip is a valid IPv4 address without leading zeroes. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `balanced_split_indices(nums)` returning all indices where left sum equals right sum. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `next_greater_elements(nums)` returning for each element the next greater element to its right or -1. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `trie_search_prefix(words, prefix)` returning all words starting with prefix sorted alphabetically. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `matrix_multiply(A, B)` multiplying two compatible 2D matrices in pure Python. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `invert_dict_grouped(d)` swapping keys and values of dict d so duplicate values map to lists of keys. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `camel_to_snake(name)` converting CamelCase identifiers like 'HTTPServerError' to 'http_server_error'. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `snake_to_camel(name)` converting 'my_var_name' to 'myVarName'. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `min_window_subarray_sum(nums, target)` returning the minimum length contiguous subarray with sum >= target, or 0. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `sort_by_bit_count(nums)` sorting non-negative integers by number of 1-bits ascending, breaking ties by value. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `intersect_sorted(a, b)` returning sorted unique elements present in both sorted lists a and b. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `count_vowels_and_consonants(s)` returning a tuple (vowels, consonants) for ASCII letters in s. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `pascal_triangle(n)` returning the first n rows of Pascal's triangle. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `dijkstra(graph, start)` returning shortest distances dict from start in a non-negative weighted graph. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `subset_sum_exists(nums, target)` returning True if any subset of nums sums to target. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `max_profit_stock(prices)` returning maximum single-transaction profit from stock prices list. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `decode_nested_brackets(s)` decoding strings like '3[a2[c]]' into 'accaccacc'. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `min_stack_class()` defining a `MinStack` supporting push, pop, top, and get_min in O(1). Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `find_missing_number(nums)` finding the missing integer in 0..n from a list of n distinct numbers. Output valid Python code inside ```python ... ```.\n```python\n",
    "Write ONLY a clean Python function `power_fast(base, exp)` computing base**exp using binary exponentiation for integer exp >= 0. Output valid Python code inside ```python ... ```.\n```python\n",

    # --- 35 MATH & MULTI-STEP LOGIC (100% disjoint!) ---
    "Compute 23 * 19 + 47 - 28 concisely in 2 lines and end with `ANSWER: <number>`.\nSolution: 23 * 19 =",
    "Compute 34 * 16 - 92 + 15 concisely in 2 lines and end with `ANSWER: <number>`.\nSolution: 34 * 16 =",
    "Compute 45 * 14 + 130 - 55 concisely in 2 lines and end with `ANSWER: <number>`.\nSolution: 45 * 14 =",
    "Compute 18 * 27 - 66 + 40 concisely in 2 lines and end with `ANSWER: <number>`.\nSolution: 18 * 27 =",
    "Compute 29 * 13 + 73 - 30 concisely in 2 lines and end with `ANSWER: <number>`.\nSolution: 29 * 13 =",
    "A train travels 240 km at 80 km/h and then 150 km at 50 km/h. Total hours? End with `ANSWER: <number>`.\nSolution: First segment = 240 / 80 =",
    "A cyclist rides 45 km at 15 km/h and then 40 km at 20 km/h. Total hours? End with `ANSWER: <number>`.\nSolution: First segment = 45 / 15 =",
    "A boat sails 90 km at 30 km/h and then 100 km at 25 km/h. Total hours? End with `ANSWER: <number>`.\nSolution: First segment = 90 / 30 =",
    "If a + b = 34 and a - b = 10, what is a? End with `ANSWER: <number>`.\nSolution: Adding both equations gives 2a =",
    "If p + q = 42 and p - q = 8, what is q? End with `ANSWER: <number>`.\nSolution: Subtracting the second from the first gives 2q =",
    "If 3x + 7 = 40, what is x? End with `ANSWER: <number>`.\nSolution: Subtracting 7 gives 3x =",
    "If 5y - 12 = 63, what is y? End with `ANSWER: <number>`.\nSolution: Adding 12 gives 5y =",
    "A rectangle has perimeter 54 cm and width 11 cm. What is its length in cm? End with `ANSWER: <number>`.\nSolution: Half perimeter = 54 / 2 =",
    "A triangle has base 18 cm and height 14 cm. What is its area in square cm? End with `ANSWER: <number>`.\nSolution: Area = 0.5 * 18 * 14 =",
    "What is 15 percent of 320? End with `ANSWER: <number>`.\nSolution: 0.15 * 320 =",
    "A jacket costs 250 dollars and is discounted by 20 percent. What is the sale price? End with `ANSWER: <number>`.\nSolution: Discount = 0.20 * 250 =",
    "A store buys 12 boxes with 15 notebooks each and sells 47 notebooks. How many notebooks remain? End with `ANSWER: <number>`.\nSolution: Total notebooks = 12 * 15 =",
    "Five friends share 185 coins equally. How many coins does each friend get? End with `ANSWER: <number>`.\nSolution: 185 / 5 =",
    "The average of four numbers is 22. Three of them are 18, 25, and 19. What is the fourth number? End with `ANSWER: <number>`.\nSolution: Sum of all four = 4 * 22 =",
    "A pump fills a tank at 12 liters per minute. How many minutes to fill 420 liters? End with `ANSWER: <number>`.\nSolution: 420 / 12 =",
    "Compute 2^8 + 3^4 concisely and end with `ANSWER: <number>`.\nSolution: 2^8 = 256, 3^4 =",
    "Compute (14 + 26) * (31 - 19) concisely and end with `ANSWER: <number>`.\nSolution: 40 * 12 =",
    "How many minutes are in 4 hours and 35 minutes? End with `ANSWER: <number>`.\nSolution: 4 * 60 + 35 =",
    "A factory makes 36 toys per hour. How many toys in 7 hours minus 18 defective toys? End with `ANSWER: <number>`.\nSolution: 36 * 7 =",
    "If 4 notebooks cost 28 dollars, how much do 9 notebooks cost? End with `ANSWER: <number>`.\nSolution: Price per notebook = 28 / 4 =",
    "What is the sum of all integers from 1 to 20? End with `ANSWER: <number>`.\nSolution: n*(n+1)/2 = 20 * 21 / 2 =",
    "A cube has edge length 6 cm. What is its volume in cubic cm? End with `ANSWER: <number>`.\nSolution: Volume = 6^3 =",
    "A cube has edge length 5 cm. What is its total surface area in square cm? End with `ANSWER: <number>`.\nSolution: Surface area = 6 * 5^2 =",
    "Two pipes fill a pool at 6 and 9 liters/min together. How many minutes for 300 liters? End with `ANSWER: <number>`.\nSolution: Combined rate = 6 + 9 =",
    "Compute 720 / 12 + 19 * 4 concisely and end with `ANSWER: <number>`.\nSolution: 720 / 12 = 60, 19 * 4 =",
    "If a number doubled and increased by 9 equals 57, what is the number? End with `ANSWER: <number>`.\nSolution: 2n = 57 - 9 =",
    "A class has 18 boys and 22 girls. What percentage of the class are boys? End with `ANSWER: <number>`.\nSolution: Total students = 40; 18 / 40 =",
    "Compute 125 * 8 - 375 concisely and end with `ANSWER: <number>`.\nSolution: 125 * 8 =",
    "A bus leaves at 08:20 and arrives at 11:05. How many minutes was the trip? End with `ANSWER: <number>`.\nSolution: From 08:20 to 11:20 is 180 minutes, minus 15 =",
    "If 2x + 3y = 31 and x = 5, what is y? End with `ANSWER: <number>`.\nSolution: 2(5) + 3y = 31, so 3y =",

    # --- 35 ARABIC MSA SCIENCE, TECH, HISTORY & GEOGRAPHY (100% disjoint!) ---
    "اشرح بإيجاز ودقة علمية في جملتين عملية البناء الضوئي في النباتات وأهميتها للحياة.\nالشرح: البناء الضوئي هو",
    "اشرح بإيجاز في جملتين الفرق بين المعالج المركزي CPU ومعالج الرسوميات GPU في الحاسوب.\nالشرح: الفرق الرئيسي هو أن",
    "اشرح بإيجاز ودقة علمية في جملتين كيف يعمل القلب في ضخ الدم داخل جسم الإنسان.\nالشرح: يعمل القلب كمضخة",
    "اشرح بإيجاز في جملتين ما هي الشبكة العصبية الاصطناعية وكيف تتعلم من البيانات.\nالشرح: الشبكة العصبية الاصطناعية هي",
    "اشرح بإيجاز ودقة علمية في جملتين سبب تعاقب الليل والنهار على كوكب الأرض.\nالشرح: يحدث تعاقب الليل والنهار بسبب",
    "اشرح بإيجاز في جملتين الفرق بين بروتوكول HTTP وبروتوكول HTTPS في تصفح الإنترنت.\nالشرح: الفرق الأساسي هو أن",
    "اشرح بإيجاز ودقة علمية في جملتين ما هو الحمض النووي DNA وما وظيفته في الخلية.\nالشرح: الحمض النووي DNA هو",
    "اشرح بإيجاز في جملتين كيف تعمل الألواح الشمسية في تحويل ضوء الشمس إلى كهرباء.\nالشرح: تعتمد الألواح الشمسية على",
    "اشرح بإيجاز ودقة علمية في جملتين ما هي دورة الماء في الطبيعة.\nالشرح: دورة الماء هي",
    "اشرح بإيجاز في جملتين ما هو التشفير الرقمي ولماذا يُستخدم في حماية المعلومات.\nالشرح: التشفير الرقمي هو",
    "اشرح بإيجاز ودقة علمية في جملتين الفرق بين الذرة والجزيء في الكيمياء.\nالشرح: الذرة هي أصغر وحدة",
    "اشرح بإيجاز في جملتين دور نظام التشغيل في إدارة موارد الحاسوب.\nالشرح: نظام التشغيل هو البرنامج",
    "اشرح بإيجاز ودقة علمية في جملتين لماذا تظهر السماء باللون الأزرق نهارًا.\nالشرح: تظهر السماء زرقاء بسبب",
    "اشرح بإيجاز في جملتين ما هي الحوسبة السحابية وما أبرز فوائدها للشركات.\nالشرح: الحوسبة السحابية هي",
    "اشرح بإيجاز ودقة علمية في جملتين ما هو الجهاز المناعي وكيف يحمي الجسم من الأمراض.\nالشرح: الجهاز المناعي هو",
    "اشرح بإيجاز في جملتين الفرق بين البرمجة المترجمة Compiled والمفسَّرة Interpreted.\nالشرح: في اللغات المترجمة يتم",
    "اشرح بإيجاز ودقة علمية في جملتين كيف تتكون الزلازل في القشرة الأرضية.\nالشرح: تحدث الزلازل نتيجة",
    "اشرح بإيجاز في جملتين ما هي قاعدة البيانات العلائقية ولماذا تُستخدم لغة SQL معها.\nالشرح: قاعدة البيانات العلائقية هي",
    "اشرح بإيجاز ودقة علمية في جملتين ما هو الغلاف الجوي وما دوره في حماية الأرض.\nالشرح: الغلاف الجوي هو",
    "اشرح بإيجاز في جملتين الفرق بين الذاكرة المخبئية Cache والذاكرة الرئيسية.\nالشرح: الذاكرة المخبئية هي",
    "عاصمة المملكة المغربية هي مدينة",
    "عاصمة المملكة الأردنية الهاشمية هي مدينة",
    "عاصمة دولة الإمارات العربية المتحدة هي مدينة",
    "عاصمة دولة الكويت هي مدينة",
    "عاصمة إيطاليا هي مدينة",
    "عاصمة ألمانيا هي مدينة",
    "عاصمة إسبانيا هي مدينة",
    "أطول نهر في قارة أفريقيا هو نهر",
    "أعلى قمة جبلية على سطح الأرض هي قمة",
    "الكوكب الأحمر في المجموعة الشمسية هو كوكب",
    "الغاز الأكثر وفرة في الغلاف الجوي للأرض هو غاز",
    "العالم المسلم الذي أسس علم الجبر هو",
    "الرمز الكيميائي لعنصر الأكسجين هو",
    "الرمز الكيميائي لعنصر الحديد هو",
    "وحدة قياس القوة الكهربائية أو الجهد الكهربائي هي",

    # --- 30 ENGLISH FACTS, SCIENCE & CS (100% disjoint!) ---
    "The capital of Italy is",
    "The capital of Germany is",
    "The capital of Canada is",
    "The capital of Australia is",
    "The capital of Brazil is",
    "The capital of South Korea is",
    "The capital of Spain is",
    "The capital of Turkey is",
    "The chemical symbol for iron is",
    "The chemical symbol for silver is",
    "The chemical symbol for sodium is",
    "The chemical symbol for potassium is",
    "The chemical symbol for carbon dioxide is",
    "The chemical symbol for table salt is",
    "The planet known as the Red Planet is",
    "The planet famous for its prominent ring system is",
    "The hardest naturally occurring mineral on the Mohs scale is",
    "The powerhouse organelle of a eukaryotic cell is the",
    "The speed of light in a vacuum is approximately",
    "The SI unit of electrical resistance is the",
    "The SI unit of force is the",
    "In computer science, the average time complexity of quicksort is",
    "In computer science, a hash table provides average lookup time of",
    "In computer science, a stack follows the ordering principle known as",
    "In computer science, a queue follows the ordering principle known as",
    "The programming language created by Guido van Rossum in 1991 is",
    "The largest ocean on Earth is the",
    "The freezing point of pure water at standard atmospheric pressure in Celsius is",
    "The boiling point of pure water at standard atmospheric pressure in Celsius is",
    "Explain concisely in two sentences how HTTPS uses TLS to secure web traffic.\nExplanation:",
]


def main():
    t0 = time.time()
    print(f"=== Loading Qwen3.8-27B (4-bit NF4, bf16 compute) on {torch.cuda.get_device_name(0)} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        quantization_config=bnb_cfg,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    model.eval()
    lm, layers, final_norm, lm_head = get_lm_components(model)
    n_layers = len(layers)
    print(f"  LOADED in {time.time()-t0:.1f}s | layers={n_layers} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # =========================================================================
    # PART 1A: FULL 64-LAYER PATCHSCOPES + LOGIT LENS DEPTH MAP (L0 -> L63)
    # =========================================================================
    print("\n=== PART 1A: FULL 64-LAYER PATCHSCOPES + LOGIT LENS (L0..L63) ===", flush=True)
    t_ps = time.time()

    ps_prompts = [
        {"id": "EN_Saudi",    "prompt": "The capital of Saudi Arabia is", "targets": ["Riyadh", "riyadh", "Saudi", "Arabia"]},
        {"id": "AR_Saudi",    "prompt": "عاصمة المملكة العربية السعودية هي", "targets": ["الرياض", "رياض", "السعودية"]},
        {"id": "PY_BinSearch","prompt": "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <=", "targets": ["hi", "mid", "binary", "while"]},
        {"id": "EN_Gold",     "prompt": "The chemical symbol for gold is", "targets": ["Au", "gold", "Gold"]},
        {"id": "EN_Einstein", "prompt": "Albert Einstein was born in the country of", "targets": ["Germany", "German", "Ulm", "Switzerland"]},
        {"id": "EN_Math",     "prompt": "12 + 15 equals", "targets": ["27", "twenty"]},
    ]

    # Canonical Patchscopes Identity Prompt!
    # We find the exact token index of '?' and inject norm-matched h^(l) at target layer T_LAYER=2!
    T_LAYER = 2
    target_prefix = "cat -> cat\n1135 -> 1135\nParis -> Paris\n"
    target_prompt = target_prefix + "? ->"
    tgt_ids_full = tok(target_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
    pref_len = tok(target_prefix, return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1]
    pos_q = pref_len  # the '?' token position!
    print(f"  Patchscopes target_prompt tokens={tgt_ids_full.shape[1]}, pos_q={pos_q} -> {tok.decode([int(tgt_ids_full[0, pos_q])])!r}", flush=True)

    # Measure natural norm at (T_LAYER, pos_q) in target prompt
    nat_norm_box = {}
    def _cap_nat(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        nat_norm_box["norm"] = h[0, pos_q].float().norm().item()
    hk_nat = layers[T_LAYER].register_forward_hook(_cap_nat)
    with torch.no_grad():
        _ = model(input_ids=tgt_ids_full, use_cache=False)
    hk_nat.remove()
    target_nat_norm = nat_norm_box["norm"]
    print(f"  Natural target norm at layer {T_LAYER}, pos_q={pos_q}: {target_nat_norm:.3f}", flush=True)

    def run_patchscopes_batch(vecs_64, batch_size=16, max_new_tokens=6, scale_mult=1.0):
        """vecs_64: tensor (N, 5120) on cuda:0 float32. Returns list of decoded strings of length N."""
        N = vecs_64.shape[0]
        outputs = []
        tgt_len = tgt_ids_full.shape[1]
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            B = e - s
            v_batch = vecs_64[s:e]  # (B, 5120)
            v_norms = v_batch.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            v_scaled = (v_batch / v_norms * (target_nat_norm * scale_mult)).to(torch.bfloat16)

            def _patch_hook(mod, inp, out):
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                if h.shape[1] == tgt_len:
                    h = h.clone()
                    h[:, pos_q, :] = v_scaled.to(h.device, h.dtype)
                    return (h,) + out[1:] if is_tup else h
                return out

            hk = layers[T_LAYER].register_forward_hook(_patch_hook)
            try:
                inp_b = tgt_ids_full.expand(B, -1).contiguous()
                attn_b = torch.ones_like(inp_b)
                with torch.no_grad():
                    gen = model.generate(
                        input_ids=inp_b,
                        attention_mask=attn_b,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tok.eos_token_id,
                    )
                for b in range(B):
                    new_toks = gen[b, tgt_len:]
                    txt = tok.decode(new_toks, skip_special_tokens=True).split("\n")[0].strip()
                    outputs.append(txt)
            finally:
                hk.remove()
        return outputs

    ps_all_results = []
    for item in ps_prompts:
        ids = tok(item["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
        captured = {}
        hooks = []
        for li in range(n_layers):
            def _make_hk(idx):
                def _hk(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[idx] = h[0, -1, :].detach().float()
                return _hk
            hooks.append(layers[li].register_forward_hook(_make_hk(li)))
        with torch.no_grad():
            _ = model(input_ids=ids, use_cache=False)
        for hk in hooks:
            hk.remove()

        H = torch.stack([captured[li] for li in range(n_layers)], dim=0)  # (64, 5120)
        h_final = H[-1] / H[-1].norm().clamp_min(1e-6)

        # Direct Logit Lens for all 64 layers!
        with torch.no_grad():
            H_normed = final_norm(H.to(torch.bfloat16))
            logits_all = lm_head(H_normed).float()  # (64, vocab)
            probs_all = torch.softmax(logits_all, dim=-1)
            top3_p, top3_i = torch.topk(probs_all, k=3, dim=-1)

        # Patchscopes self-decoding for all 64 layers!
        ps_decodes = run_patchscopes_batch(H, batch_size=16, max_new_tokens=7, scale_mult=1.0)

        layer_rows = []
        first_ll_hit = None
        first_ps_hit = None
        targs_low = [t.lower() for t in item["targets"]]
        for li in range(n_layers):
            ll_toks = [tok.decode([int(top3_i[li, k])]) for k in range(3)]
            ll_probs = [round(float(top3_p[li, k]), 4) for k in range(3)]
            cos_final = round(float(torch.dot(H[li] / H[li].norm().clamp_min(1e-6), h_final)), 4)
            h_norm = round(float(H[li].norm()), 2)
            ps_txt = ps_decodes[li]

            if first_ll_hit is None and any(tl in ll_toks[0].lower() for tl in targs_low):
                first_ll_hit = li
            if first_ps_hit is None and any(tl in ps_txt.lower() for tl in targs_low):
                first_ps_hit = li

            layer_rows.append({
                "layer": li,
                "norm": h_norm,
                "cos_to_L63": cos_final,
                "logit_lens_top1": ll_toks[0],
                "logit_lens_p1": ll_probs[0],
                "logit_lens_top3": ll_toks,
                "patchscopes": ps_txt,
            })

        ps_all_results.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "targets": item["targets"],
            "first_logit_lens_hit_layer": first_ll_hit,
            "first_patchscopes_hit_layer": first_ps_hit,
            "layers": layer_rows,
        })
        print(f"  [64L {item['id']:12s}] first_Patchscopes_hit=L{first_ps_hit} | first_LogitLens_hit=L{first_ll_hit} | "
              f"L8='{layer_rows[8]['patchscopes'][:24]}' | L24='{layer_rows[24]['patchscopes'][:24]}' | "
              f"L40='{layer_rows[40]['patchscopes'][:24]}' | L56='{layer_rows[56]['patchscopes'][:24]}' | L63='{layer_rows[63]['patchscopes'][:24]}'", flush=True)

    print(f"  Part 1A done in {time.time()-t_ps:.1f}s!", flush=True)

    # =========================================================================
    # PART 1B: INTERIOR-LAYER NEURON-TO-TEXT PATCHSCOPES + TWIN CHECK
    # =========================================================================
    print("\n=== PART 1B: INTERIOR-LAYER NEURON PATCHSCOPES (L4..L63) ===", flush=True)
    t_np = time.time()
    probe_layers = [4, 12, 20, 28, 36, 44, 54, 63]
    neuron_ps_results = []

    for li in probe_layers:
        W = load_down_proj_bf16(li)  # (5120, 17408)
        norms = W.norm(dim=0).clamp_min(1e-8)
        Wn = W / norms[None, :]
        # Find top 3 highest-cosine twin pairs in this layer (using GPU fast matmul!)
        Wn_g = Wn.to("cuda:0", dtype=torch.float16)
        S = (Wn_g.T @ Wn_g).float()
        S.fill_diagonal_(-1.0)
        max_v, max_j = S.max(dim=1)
        order = torch.argsort(max_v, descending=True)
        picked_pairs = []
        used = set()
        for idx in order[:400].tolist():
            j = int(max_j[idx].item())
            if idx in used or j in used:
                continue
            picked_pairs.append((idx, j, float(max_v[idx].item())))
            used.add(idx); used.add(j)
            if len(picked_pairs) >= 4:
                break
        del Wn_g, S
        torch.cuda.empty_cache()

        # Decode BOTH members of each twin pair via Patchscopes + Direct Logit Lens!
        vecs = []
        meta = []
        for a, b, cval in picked_pairs:
            vecs.append(W[:, a])
            vecs.append(W[:, b])
            meta.append((a, b, cval))
        V = torch.stack(vecs, dim=0).to("cuda:0")  # (8, 5120)
        ps_txts = run_patchscopes_batch(V, batch_size=8, max_new_tokens=6, scale_mult=1.35)
        with torch.no_grad():
            ll_logits = lm_head(final_norm(V.to(torch.bfloat16))).float()
            ll_top3 = torch.topk(ll_logits, k=3, dim=-1).indices

        pair_entries = []
        for k, (a, b, cval) in enumerate(meta):
            pa, pb = ps_txts[2 * k], ps_txts[2 * k + 1]
            lla = [tok.decode([int(x)]) for x in ll_top3[2 * k]]
            llb = [tok.decode([int(x)]) for x in ll_top3[2 * k + 1]]
            pair_entries.append({
                "neuron_a": a, "neuron_b": b, "down_cos": round(cval, 4),
                "patchscopes_a": pa, "patchscopes_b": pb,
                "logit_lens_a": lla, "logit_lens_b": llb,
            })
        neuron_ps_results.append({"layer": li, "top_twin_pairs": pair_entries})
        p0 = pair_entries[0]
        print(f"  [Neurons L{li:02d}] top_twin=({p0['neuron_a']},{p0['neuron_b']}) cos={p0['down_cos']:.3f} | "
              f"PS_a='{p0['patchscopes_a']}' vs PS_b='{p0['patchscopes_b']}' | LL_a={p0['logit_lens_a']}", flush=True)

    print(f"  Part 1B done in {time.time()-t_np:.1f}s!", flush=True)

    # Save Patchscopes JSON + Human-Readable 64-Layer Text Book!
    ps_json_path = os.path.join(OUT_DIR, "patchscopes_64layer_results.json")
    with open(ps_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "Qwen/Qwen3.8-27B",
            "n_layers": n_layers,
            "patchscopes_target_layer": T_LAYER,
            "patchscopes_target_prompt": target_prompt,
            "prompt_depth_maps": ps_all_results,
            "interior_neuron_twins": neuron_ps_results,
        }, f, ensure_ascii=False, indent=2)

    book_path = os.path.join(OUT_DIR, "qwen38_27b_64layer_patchscopes_book.txt")
    with open(book_path, "w", encoding="utf-8") as f:
        f.write("========================================================================\n")
        f.write("  QWEN3.8-27B FULL 64-LAYER HUMAN-READABLE DEPTH MAP (L0 -> L63)\n")
        f.write("  Decoded via Self-Translating Patchscopes vs Direct Logit Lens\n")
        f.write("========================================================================\n\n")
        for res in ps_all_results:
            f.write(f"PROMPT [{res['id']}]: {res['prompt']!r}\n")
            f.write(f"  First Patchscopes Concept Hit: L{res['first_patchscopes_hit_layer']} | "
                    f"First Logit Lens Hit: L{res['first_logit_lens_hit_layer']}\n")
            f.write(f"  {'Layer':5s} | {'Norm':6s} | {'CosL63':6s} | {'LogitLens Top1 (p)':24s} | Patchscopes Self-Readout\n")
            f.write("  " + "-" * 96 + "\n")
            for r in res["layers"]:
                ll_s = f"{r['logit_lens_top1']!r} ({r['logit_lens_p1']:.2f})"
                f.write(f"  L{r['layer']:02d}   | {r['norm']:6.1f} | {r['cos_to_L63']:6.3f} | {ll_s:24s} | {r['patchscopes']}\n")
            f.write("\n")
        f.write("\n========================================================================\n")
        f.write("  INTERIOR-LAYER TWIN NEURON PATCHSCOPES (L4 -> L63)\n")
        f.write("========================================================================\n\n")
        for nres in neuron_ps_results:
            f.write(f"--- LAYER {nres['layer']:02d} ---\n")
            for p in nres["top_twin_pairs"]:
                f.write(f"  Twin ({p['neuron_a']:05d}, {p['neuron_b']:05d}) cos={p['down_cos']:.3f} | "
                        f"PS: {p['patchscopes_a']!r} <-> {p['patchscopes_b']!r} | LL_a={p['logit_lens_a']}\n")
            f.write("\n")
    print(f"  Saved 64-layer book -> {book_path}", flush=True)

    # =========================================================================
    # PART 2: GENERATE TEACHER SELF-DISTILLATION CORPUS (160 DISJOINT PROMPTS!)
    # =========================================================================
    print(f"\n=== PART 2: GENERATING TEACHER SELF-DISTILLATION CORPUS ({len(TEACHER_PROMPTS)} DISJOINT PROMPTS) ===", flush=True)
    t_gen = time.time()
    teacher_rows = []
    batch_sz = 8
    for s in range(0, len(TEACHER_PROMPTS), batch_sz):
        batch_p = TEACHER_PROMPTS[s:s + batch_sz]
        enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda:0")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=140,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.eos_token_id,
            )
        for bi, pr in enumerate(batch_p):
            comp = tok.decode(gen[bi, in_len:], skip_special_tokens=True)
            # Clean stop for code prompts
            if "```python\n" in pr and "```" in comp:
                comp = comp.split("```")[0] + "```"
            teacher_rows.append({"prompt": pr, "completion": comp, "full_text": pr + comp})
        if (s // batch_sz) % 4 == 0 or s + batch_sz >= len(TEACHER_PROMPTS):
            print(f"  [teacher gen] {min(s+batch_sz, len(TEACHER_PROMPTS))}/{len(TEACHER_PROMPTS)} done in {time.time()-t_gen:.1f}s", flush=True)

    distill_path = os.path.join(OUT_DIR, "teacher_distill.jsonl")
    with open(distill_path, "w", encoding="utf-8") as f:
        for row in teacher_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Saved {len(teacher_rows)} teacher examples -> {distill_path} in {time.time()-t_gen:.1f}s!", flush=True)

    # =========================================================================
    # PART 3: EXACT 64-LAYER MLP ACTIVATION CALIBRATION (for Wanda+Twin Pruning!)
    # =========================================================================
    print("\n=== PART 3: EXACT 64-LAYER MLP ACTIVATION CALIBRATION ===", flush=True)
    t_cal = time.time()
    n_ff = 17408
    sum_sq = torch.zeros((n_layers, n_ff), dtype=torch.float64, device="cuda:0")
    sum_abs = torch.zeros((n_layers, n_ff), dtype=torch.float64, device="cuda:0")
    tok_count = 0

    cal_mask_box = {"mask": None}
    cal_hooks = []
    for li in range(n_layers):
        def _make_cal(idx):
            def _pre_hk(mod, inp):
                x = inp[0]  # (B, T, 17408)
                xf = x.detach().float().reshape(-1, n_ff)
                m = cal_mask_box["mask"]
                if m is not None and m.shape[0] == xf.shape[0]:
                    xf = xf[m]
                sum_sq[idx] += (xf * xf).sum(dim=0, dtype=torch.float64)
                sum_abs[idx] += xf.abs().sum(dim=0, dtype=torch.float64)
            return _pre_hk
        cal_hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(_make_cal(li)))

    # Use 80 diverse teacher full texts (balanced code + math + Arabic + English facts) for exact activation stats!
    cal_texts = [teacher_rows[i]["full_text"] for i in range(0, len(teacher_rows), 2)]
    for s in range(0, len(cal_texts), 4):
        batch_t = cal_texts[s:s + 4]
        enc = tok(batch_t, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda:0")
        m = enc["attention_mask"].reshape(-1).bool()
        cal_mask_box["mask"] = m
        tok_count += int(m.sum().item())
        with torch.no_grad():
            _ = model(**enc, use_cache=False)

    for hk in cal_hooks:
        hk.remove()

    act_rms = torch.sqrt((sum_sq / max(1, tok_count)).clamp_min(1e-12)).cpu().float()
    act_mean_abs = (sum_abs / max(1, tok_count)).cpu().float()
    calib_path = os.path.join(OUT_DIR, "calib_mlp_stats.pt")
    torch.save({
        "act_rms": act_rms,
        "act_mean_abs": act_mean_abs,
        "tok_count": tok_count,
        "n_texts": len(cal_texts),
    }, calib_path)
    print(f"  Calibration saved -> {calib_path} | tokens={tok_count} | time={time.time()-t_cal:.1f}s", flush=True)
    print(f"\n=== EXP_A COMPLETE in {time.time()-t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
