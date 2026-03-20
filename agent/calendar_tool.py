import os
from datetime import datetime, timedelta, timezone
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from config.settings import GOOGLE_SCOPES as SCOPES

CREDENTIALS_PATH = "credentials/credentials.json"
TOKEN_PATH = "credentials/gmail_token.json"


def get_calendar_service():
    """Authenticate and return Calendar API service.
    
    Notice this is almost identical to get_gmail_service().
    Same OAuth flow, different API being built at the end.
    This is the Google API pattern — auth once, use many services.
    """
    creds = None

    if os.path.exists(TOKEN_PATH):
        creds = Credentials.from_authorized_user_file(TOKEN_PATH, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_PATH, SCOPES)
            creds = flow.run_local_server(port=8080)

        with open(TOKEN_PATH, "w") as token:
            token.write(creds.to_json())

    # Only difference from Gmail — we build "calendar" service here
    return build("calendar", "v3", credentials=creds)


def fetch_events(calendar_id="primary", hours_ahead=10):
    """Fetch calendar events for the next N hours.
    
    Why hours_ahead instead of hours_lookback like Gmail?
    Because emails are the PAST (what happened while you were away)
    and calendar is the FUTURE (what's coming up today).
    Two different time directions — both matter for a morning briefing.
    """
    service = get_calendar_service()

    # Time window — from NOW to N hours ahead
    # Google Calendar API requires RFC3339 format with timezone
    now = datetime.now(timezone.utc)
    end = now + timedelta(hours=hours_ahead)

    time_min = now.isoformat()
    time_max = end.isoformat()

    # Fetch events in the time window
    events_result = service.events().list(
        calendarId=calendar_id,
        timeMin=time_min,
        timeMax=time_max,
        singleEvents=True,         # Expand recurring events
        orderBy="startTime"        # Chronological order
    ).execute()

    events = events_result.get("items", [])

    if not events:
        return []

    return [parse_event(event) for event in events]


def parse_event(event):
    """Extract the useful parts from a calendar event.
    
    Google returns a LOT of data per event — we only 
    need a small subset. Always trim data before 
    sending to LLM — saves tokens, improves focus.
    """
    # Handle all-day events (date) vs timed events (dateTime)
    start = event["start"].get("dateTime", event["start"].get("date", "Unknown"))
    end   = event["end"].get("dateTime", event["end"].get("date", "Unknown"))

    # Format time to be readable — "2024-01-15T14:30:00+05:30" → "02:30 PM"
    try:
        start_dt = datetime.fromisoformat(start)
        end_dt   = datetime.fromisoformat(end)
        start_str = start_dt.strftime("%I:%M %p")
        end_str   = end_dt.strftime("%I:%M %p")
    except Exception:
        start_str = start
        end_str   = end

    # Extract attendees if any
    attendees = event.get("attendees", [])
    attendee_emails = [a.get("email", "") for a in attendees if not a.get("self")]

    return {
        "title":     event.get("summary", "Untitled Event"),
        "start":     start_str,
        "end":       end_str,
        "location":  event.get("location", ""),
        "attendees": attendee_emails,
        "description": event.get("description", "")[:200]  # Limit like emails
    }