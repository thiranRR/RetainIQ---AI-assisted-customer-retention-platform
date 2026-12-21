
from google import genai

client = genai.Client()

r = client.models.generate_content(
    model="models/gemini-3.5-flash-lite",
    contents="Say hello in five words."
)

print(r.text)
