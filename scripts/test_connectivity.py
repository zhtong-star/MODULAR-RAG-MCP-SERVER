"""
Test connectivity for all three models configured in config/settings.yaml
- LLM: deepseek-ai/DeepSeek-V3.2
- Embedding: Qwen/Qwen3-Embedding-4B
- Vision LLM: Qwen/Qwen3-VL-8B-Thinking
"""
import os
import sys
import time
import struct
import zlib
import base64
import requests

API_BASE = "https://api.siliconflow.cn/v1"
API_KEY = os.environ.get("SILICONFLOW_API_KEY", "").strip()

if not API_KEY:
    print("ERROR: SILICONFLOW_API_KEY environment variable is not set.", file=sys.stderr)
    print("Set it before running, e.g.:", file=sys.stderr)
    print("  export SILICONFLOW_API_KEY=your_api_key  (Linux/macOS)", file=sys.stderr)
    print("  $env:SILICONFLOW_API_KEY='your_api_key'  (Windows PowerShell)", file=sys.stderr)
    sys.exit(2)

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}


def test_llm():
    """Test LLM: deepseek-ai/DeepSeek-V3.2"""
    print("=" * 60)
    print("[LLM] Testing: deepseek-ai/DeepSeek-V3.2")
    print("=" * 60)

    payload = {
        "model": "deepseek-ai/DeepSeek-V3.2",
        "messages": [
            {"role": "user", "content": "Say 'hello' in exactly one word, lowercase, no punctuation."}
        ],
        "max_tokens": 32,
        "temperature": 0.0,
    }

    try:
        start = time.time()
        resp = requests.post(f"{API_BASE}/chat/completions", json=payload, headers=HEADERS, timeout=30)
        elapsed = time.time() - start

        if resp.status_code == 200:
            data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            print(f"  [OK] Status:  200 OK ({elapsed:.2f}s)")
            print(f"  Response: {content}")
            print(f"  Tokens:  prompt={usage.get('prompt_tokens')}, completion={usage.get('completion_tokens')}, total={usage.get('total_tokens')}")
            print(f"  Model:   {data.get('model', 'N/A')}")
            return True
        else:
            print(f"  [FAIL] Status:  {resp.status_code}")
            print(f"  Body:    {resp.text[:500]}")
            return False
    except requests.RequestException as e:
        print(f"  [FAIL] Error:   {e}")
        return False


def test_embedding():
    """Test Embedding: Qwen/Qwen3-Embedding-4B"""
    print()
    print("=" * 60)
    print("[EMBEDDING] Testing: Qwen/Qwen3-Embedding-4B")
    print("=" * 60)

    payload = {
        "model": "Qwen/Qwen3-Embedding-4B",
        "input": "Hello, this is a connectivity test.",
    }

    try:
        start = time.time()
        resp = requests.post(f"{API_BASE}/embeddings", json=payload, headers=HEADERS, timeout=30)
        elapsed = time.time() - start

        if resp.status_code == 200:
            data = resp.json()
            embedding = data["data"][0]["embedding"]
            usage = data.get("usage", {})
            print(f"  [OK] Status:     200 OK ({elapsed:.2f}s)")
            print(f"  Dimensions: {len(embedding)}")
            print(f"  Preview:    [{', '.join(f'{v:.4f}' for v in embedding[:5])} ...]")
            print(f"  Tokens:     prompt={usage.get('prompt_tokens')}, total={usage.get('total_tokens')}")
            print(f"  Model:      {data.get('model', 'N/A')}")

            if len(embedding) != 2560:
                print(f"  [WARN] Expected 2560 dims, got {len(embedding)}")
                return False
            return True
        else:
            print(f"  [FAIL] Status:  {resp.status_code}")
            print(f"  Body:    {resp.text[:500]}")
            return False
    except requests.RequestException as e:
        print(f"  [FAIL] Error:   {e}")
        return False


def test_vision():
    """Test Vision LLM: Qwen/Qwen3-VL-8B-Thinking"""
    print()
    print("=" * 60)
    print("[VISION] Testing: Qwen/Qwen3-VL-8B-Thinking")
    print("=" * 60)

    # Generate a valid 32x32 red PNG at runtime
    def make_png(w=32, h=32):
        """Generate a minimal valid PNG and return base64."""
        def chunk(ctype, data):
            c = ctype + data
            crc = struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
            return struct.pack(">I", len(data)) + c + crc
        # Raw image data: red pixels (filter byte 0 + RGB for each row)
        raw = b""
        for _ in range(h):
            raw += b"\x00" + b"\xff\x00\x00" * w  # filter=none, red=255, green=0, blue=0
        compressed = zlib.compress(raw)
        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", compressed)
        png += chunk(b"IEND", b"")
        return base64.b64encode(png).decode()

    tiny_png_base64 = make_png(64, 64)

    payload = {
        "model": "Qwen/Qwen3-VL-8B-Thinking",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in exactly one short sentence."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{tiny_png_base64}"},
                    },
                ],
            }
        ],
        "max_tokens": 128,
        "temperature": 0.0,
    }

    try:
        start = time.time()
        resp = requests.post(f"{API_BASE}/chat/completions", json=payload, headers=HEADERS, timeout=60)
        elapsed = time.time() - start

        if resp.status_code == 200:
            data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            print(f"  [OK] Status:  200 OK ({elapsed:.2f}s)")
            print(f"  Response: {content}")
            print(f"  Tokens:  prompt={usage.get('prompt_tokens')}, completion={usage.get('completion_tokens')}, total={usage.get('total_tokens')}")
            print(f"  Model:   {data.get('model', 'N/A')}")
            return True
        else:
            print(f"  [FAIL] Status:  {resp.status_code}")
            print(f"  Body:    {resp.text[:500]}")
            return False
    except requests.RequestException as e:
        print(f"  [FAIL] Error:   {e}")
        return False


def main():
    print()
    print("+" + "-" * 58 + "+")
    print("|   SiliconFlow Model Connectivity Test                 |")
    print("+" + "-" * 58 + "+")
    print(f"  API Base: {API_BASE}")
    print()

    results = {}

    # Test 1: LLM
    results["LLM (DeepSeek-V3.2)"] = test_llm()

    # Test 2: Embedding
    results["Embedding (Qwen3-Embedding-4B)"] = test_embedding()

    # Test 3: Vision
    results["Vision (Qwen3-VL-8B-Thinking)"] = test_vision()

    # Summary
    print()
    print("=" * 60)
    print("[SUMMARY]")
    print("=" * 60)
    for name, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}]  {name}")

    all_ok = all(results.values())
    print()
    if all_ok:
        print("All 3 models connected successfully!")
    else:
        failed = [k for k, v in results.items() if not v]
        print(f"{len(failed)}/3 models failed: {', '.join(failed)}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
