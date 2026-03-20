# Agent schedule
PUNCH_IN_TIME = "10:30"

# Gmail settings
MAX_EMAILS = 20
HOURS_LOOKBACK = 16

# Calendar settings
CALENDAR_ID = "primary"
HOURS_AHEAD = 10

# LLM settings
GROQ_MODEL = "llama-3.3-70b-versatile"

# Google API Scopes — both in one place
# This ensures the token is always created with ALL permissions
GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/calendar.readonly"
]