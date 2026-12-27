# KV Cache Management (Member 5)

- An LLM writes text one token at a time.
- Each token has a key and a value vector used by attention.
- Saving them avoids recomputing earlier tokens.
- This module stores, fetches and deletes them per request.