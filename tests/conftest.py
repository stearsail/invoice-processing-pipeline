import os

# forced, not setdefault: tests must never send traces or scores, whatever .env or the shell holds
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
