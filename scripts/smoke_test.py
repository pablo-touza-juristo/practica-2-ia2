import json
import urllib.request

payload = json.dumps({"text": "New tech company launches AI product", "model": "LSTM"}).encode()
req = urllib.request.Request(
    "http://localhost:8000/predict",
    data=payload,
    headers={"Content-Type": "application/json"},
)

with urllib.request.urlopen(req) as response:
    body = response.read().decode()
    print(body)
