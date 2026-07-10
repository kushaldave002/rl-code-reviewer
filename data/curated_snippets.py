"""
Curated code snippets for reward-model training and RL evaluation.

Small, hand-written set (not the full 150k-sample Microsoft CodeReviewer
corpus referenced in early design docs -- that dataset was never actually
downloaded or processed by this project). Each snippet has a real, specific
issue matching its bug_type label, so a reward model trained on generated
feedback for these snippets has genuine signal to learn from.
"""

from typing import Any, Dict, List

SNIPPETS: List[Dict[str, Any]] = [
    # --- security ---
    {
        "code": "import pickle\n\ndef load_user(data):\n    return pickle.loads(data)",
        "bug_type": "security", "severity": 0.9, "num_lines": 4,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.2, "revision_number": 0,
    },
    {
        "code": "def run_query(user_id):\n    query = \"SELECT * FROM users WHERE id = \" + user_id\n    return db.execute(query)",
        "bug_type": "security", "severity": 0.95, "num_lines": 3,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 1,
    },
    {
        "code": "import subprocess\n\ndef ping(host):\n    subprocess.run(f\"ping -c 1 {host}\", shell=True)",
        "bug_type": "security", "severity": 0.85, "num_lines": 4,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 0,
    },
    {
        "code": "SECRET_KEY = \"sk_live_51H8xJ2K9\"\n\ndef get_config():\n    return {\"key\": SECRET_KEY}",
        "bug_type": "security", "severity": 0.8, "num_lines": 4,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.1, "revision_number": 0,
    },
    {
        "code": "def eval_expr(user_input):\n    return eval(user_input)",
        "bug_type": "security", "severity": 0.95, "num_lines": 2,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.1, "revision_number": 0,
    },
    {
        "code": "import yaml\n\ndef load_config(path):\n    with open(path) as f:\n        return yaml.load(f)",
        "bug_type": "security", "severity": 0.7, "num_lines": 5,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 0,
    },
    {
        "code": "def check_password(input_pw, stored_hash):\n    return hashlib.md5(input_pw.encode()).hexdigest() == stored_hash",
        "bug_type": "security", "severity": 0.75, "num_lines": 3,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 0,
    },
    {
        "code": "app.config['CORS_ORIGINS'] = '*'\napp.config['DEBUG'] = True",
        "bug_type": "security", "severity": 0.6, "num_lines": 2,
        "has_tests": 0, "is_function_level": 0, "language": "python",
        "complexity_score": 0.05, "revision_number": 0,
    },
    {
        "code": "def make_token(user_id):\n    return jwt.encode({\"uid\": user_id}, \"hardcoded-secret\", algorithm=\"HS256\")",
        "bug_type": "security", "severity": 0.7, "num_lines": 3,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 0,
    },
    {
        "code": "def save_upload(file):\n    path = os.path.join(\"/uploads\", file.filename)\n    file.save(path)",
        "bug_type": "security", "severity": 0.65, "num_lines": 4,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 0,
    },
    {
        "code": "def get_user(request):\n    user_id = request.args.get('id')\n    return db.query(f\"SELECT * FROM users WHERE id={user_id}\")",
        "bug_type": "security", "severity": 0.9, "num_lines": 3,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.2, "revision_number": 2,
    },
    {
        "code": "def compare_tokens(a, b):\n    return a == b",
        "bug_type": "security", "severity": 0.55, "num_lines": 2,
        "has_tests": 1, "is_function_level": 1, "language": "python",
        "complexity_score": 0.05, "revision_number": 0,
    },
    # --- logic ---
    {
        "code": "def factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n - 1)",
        "bug_type": "logic", "severity": 0.4, "num_lines": 4,
        "has_tests": 1, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 0,
    },
    {
        "code": "def get_average(nums):\n    return sum(nums) / len(nums)",
        "bug_type": "logic", "severity": 0.5, "num_lines": 2,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.05, "revision_number": 0,
    },
    {
        "code": "def find_index(items, target):\n    for i in range(len(items)):\n        if items[i] == target:\n            return i",
        "bug_type": "logic", "severity": 0.45, "num_lines": 4,
        "has_tests": 1, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 0,
    },
    {
        "code": "def is_leap_year(year):\n    return year % 4 == 0",
        "bug_type": "logic", "severity": 0.5, "num_lines": 2,
        "has_tests": 1, "is_function_level": 1, "language": "python",
        "complexity_score": 0.05, "revision_number": 0,
    },
    {
        "code": "def merge_dicts(a, b):\n    for k in b:\n        a[k] = b[k]\n    return a",
        "bug_type": "logic", "severity": 0.4, "num_lines": 4,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 0,
    },
    {
        "code": "def retry(fn, attempts=3):\n    for i in range(attempts):\n        try:\n            return fn()\n        except Exception:\n            pass",
        "bug_type": "logic", "severity": 0.6, "num_lines": 6,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.3, "revision_number": 1,
    },
    {
        "code": "def parse_int(s):\n    return int(s)",
        "bug_type": "logic", "severity": 0.5, "num_lines": 2,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.05, "revision_number": 0,
    },
    {
        "code": "def divide(a, b):\n    return a / b",
        "bug_type": "logic", "severity": 0.5, "num_lines": 2,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.05, "revision_number": 0,
    },
    {
        "code": "def dedupe(items):\n    result = []\n    for item in items:\n        if item not in result:\n            result.append(item)\n    return result",
        "bug_type": "logic", "severity": 0.3, "num_lines": 6,
        "has_tests": 1, "is_function_level": 1, "language": "python",
        "complexity_score": 0.3, "revision_number": 0,
    },
    {
        "code": "def cache_get(cache, key, default=[]):\n    return cache.get(key, default)",
        "bug_type": "logic", "severity": 0.55, "num_lines": 2,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.1, "revision_number": 0,
    },
    {
        "code": "def most_recent(events):\n    return sorted(events, key=lambda e: e.timestamp)[0]",
        "bug_type": "logic", "severity": 0.5, "num_lines": 2,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.1, "revision_number": 0,
    },
    # --- performance ---
    {
        "code": "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)",
        "bug_type": "performance", "severity": 0.7, "num_lines": 4,
        "has_tests": 1, "is_function_level": 1, "language": "python",
        "complexity_score": 0.4, "revision_number": 0,
    },
    {
        "code": "def has_duplicates(items):\n    for i in range(len(items)):\n        for j in range(len(items)):\n            if i != j and items[i] == items[j]:\n                return True\n    return False",
        "bug_type": "performance", "severity": 0.6, "num_lines": 6,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.5, "revision_number": 0,
    },
    {
        "code": "def build_report(rows):\n    report = \"\"\n    for row in rows:\n        report += str(row) + \"\\n\"\n    return report",
        "bug_type": "performance", "severity": 0.5, "num_lines": 5,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.2, "revision_number": 0,
    },
    {
        "code": "def contains(items, target):\n    return target in list(items)",
        "bug_type": "performance", "severity": 0.45, "num_lines": 2,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.1, "revision_number": 0,
    },
    {
        "code": "def load_all(ids):\n    results = []\n    for id in ids:\n        results.append(db.query(f\"SELECT * FROM items WHERE id={id}\"))\n    return results",
        "bug_type": "performance", "severity": 0.75, "num_lines": 5,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.3, "revision_number": 1,
    },
    {
        "code": "def get_max(nums):\n    sorted_nums = sorted(nums)\n    return sorted_nums[-1]",
        "bug_type": "performance", "severity": 0.4, "num_lines": 3,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 0,
    },
    {
        "code": "data = []\nfor i in range(1_000_000):\n    data.append(i * i)",
        "bug_type": "performance", "severity": 0.55, "num_lines": 3,
        "has_tests": 0, "is_function_level": 0, "language": "python",
        "complexity_score": 0.2, "revision_number": 0,
    },
    {
        "code": "def flatten(matrix):\n    result = []\n    for row in matrix:\n        for val in row:\n            result = result + [val]\n    return result",
        "bug_type": "performance", "severity": 0.5, "num_lines": 6,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.3, "revision_number": 0,
    },
    {
        "code": "def word_count(text):\n    words = text.split()\n    counts = {}\n    for w in words:\n        if w in counts:\n            counts[w] = counts[w] + 1\n        else:\n            counts[w] = 1\n    return counts",
        "bug_type": "performance", "severity": 0.3, "num_lines": 8,
        "has_tests": 1, "is_function_level": 1, "language": "python",
        "complexity_score": 0.35, "revision_number": 0,
    },
    {
        "code": "def slow_lookup(records, key):\n    for r in records:\n        if r['key'] == key:\n            return r\n    return None",
        "bug_type": "performance", "severity": 0.55, "num_lines": 5,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.25, "revision_number": 0,
    },
    # --- style ---
    {
        "code": "def f(x,y):\n  z=x+y\n  return z",
        "bug_type": "style", "severity": 0.3, "num_lines": 3,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.1, "revision_number": 0,
    },
    {
        "code": "def process(l):\n    r = []\n    for i in l:\n        r.append(i * 2)\n    return r",
        "bug_type": "style", "severity": 0.35, "num_lines": 5,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.2, "revision_number": 0,
    },
    {
        "code": "class mgr:\n    def __init__(self):\n        self.d = {}\n    def add(self, k, v):\n        self.d[k] = v",
        "bug_type": "style", "severity": 0.3, "num_lines": 5,
        "has_tests": 0, "is_function_level": 0, "language": "python",
        "complexity_score": 0.2, "revision_number": 0,
    },
    {
        "code": "def greet(name):\n    print('Hello, ' + name + '!')",
        "bug_type": "style", "severity": 0.2, "num_lines": 2,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.05, "revision_number": 0,
    },
    {
        "code": "def calc(a, b, op):\n    if op == 1:\n        return a + b\n    elif op == 2:\n        return a - b\n    elif op == 3:\n        return a * b",
        "bug_type": "style", "severity": 0.4, "num_lines": 6,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.3, "revision_number": 0,
    },
    {
        "code": "x = 1\ny = 2\ntmp = x\nx = y\ny = tmp",
        "bug_type": "style", "severity": 0.2, "num_lines": 5,
        "has_tests": 0, "is_function_level": 0, "language": "python",
        "complexity_score": 0.1, "revision_number": 0,
    },
    {
        "code": "def check(v):\n    if v == True:\n        return True\n    else:\n        return False",
        "bug_type": "style", "severity": 0.25, "num_lines": 5,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.15, "revision_number": 0,
    },
    {
        "code": "def get_data():\n    # TODO fix this later\n    return {'a': 1, 'b': 2, 'c': 3}",
        "bug_type": "style", "severity": 0.15, "num_lines": 3,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.1, "revision_number": 0,
    },
    {
        "code": "def handler(request, response, context, options, extra_data, flag1, flag2):\n    pass",
        "bug_type": "style", "severity": 0.35, "num_lines": 2,
        "has_tests": 0, "is_function_level": 1, "language": "python",
        "complexity_score": 0.2, "revision_number": 0,
    },
    {
        "code": "l1 = [1,2,3]\nl2=[4,5,6]\nresult=[]\nfor i in range(len(l1)):\n    result.append(l1[i]+l2[i])",
        "bug_type": "style", "severity": 0.3, "num_lines": 5,
        "has_tests": 0, "is_function_level": 0, "language": "python",
        "complexity_score": 0.25, "revision_number": 0,
    },
]


def load_curated_snippets() -> List[Dict[str, Any]]:
    """Return the curated snippet list (40 samples, 10 per bug_type)."""
    return SNIPPETS
