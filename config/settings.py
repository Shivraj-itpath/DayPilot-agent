# Agent schedule
PUNCH_IN_TIME = "10:30"

# Gmail settings
MAX_EMAILS = 20
HOURS_LOOKBACK = 16

# Calendar settings
CALENDAR_ID = "primary"
HOURS_AHEAD = 10

# LLM settings
# GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_MODEL = "llama-3.1-8b-instant"

# Google API Scopes
GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/calendar.readonly"
]

# Memory settings
MEMORY_PATH = "./memory"            # Where Chroma stores data on diskc
COLLECTION_NAME = "emails"          # Name of our Chroma collection
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K_RESULTS = 5                   # How many similar emails to retrieve

# Status system — extensible, all logic driven from here
VALID_STATUSES = [
    "pending",      # needs action
    "done",         # completed
    "archived",     # not important, keep in history
    "snoozed",      # remind tomorrow (future)
    "watching",     # monitoring, no action yet
    "delegated"     # waiting on someone else
]

# Statuses that appear in To-Do
TODO_STATUSES = ["pending", "snoozed"]

# Statuses considered resolved
RESOLVED_STATUSES = ["done", "archived", "delegated"]