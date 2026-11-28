"""Vision smoke test: send a small solid-red PNG and ask for its color.

Usage: python3 vision.py [URL]   (expects an answer like "Red")
"""
import base64, json, struct, sys, urllib.request, zlib
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8095"
w = h = 64
raw = b"".join(b"\x00" + bytes([220, 30, 30]) * w for _ in range(h))
chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
body = {"temperature": 0, "max_tokens": 20, "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
    {"type": "text", "text": "What single color fills this image? One word."}]}]}
r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
res = json.load(urllib.request.urlopen(r, timeout=300))
print("vision:", res["choices"][0]["message"]["content"].strip(), f"({res['timings']['prompt_ms']:.0f} ms prompt)")
