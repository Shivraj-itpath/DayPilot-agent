import os
import base64
from datetime import datetime, timedelta
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from config.settings import GOOGLE_SCOPES as SCOPES

# SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
CREDENTIALS_PATH = "credentials/credentials.json"
TOKEN_PATH = "credentials/gmail_token.json"


def get_gmail_service():
    """Authenticate and return Gmail API service."""
    creds = None

    # Load existing token if available
    if os.path.exists(TOKEN_PATH):
        creds = Credentials.from_authorized_user_file(TOKEN_PATH, SCOPES)

    # If no valid token, authenticate
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_PATH, SCOPES)
            creds = flow.run_local_server(port=8080, open_browser=True)

        # Save token for next run
        with open(TOKEN_PATH, "w") as token:
            token.write(creds.to_json())

    return build("gmail", "v1", credentials=creds)


def fetch_emails(hours_lookback=16, max_emails=20):
    """Fetch emails from the last N hours."""
    service = get_gmail_service()

    # Calculate time window
    after_time = datetime.now() - timedelta(hours=hours_lookback)
    after_timestamp = int(after_time.timestamp())
    query = f"after:{after_timestamp}"

    # Search inbox
    results = service.users().messages().list(
        userId="me",
        q=query,
        maxResults=max_emails,
        labelIds=["INBOX"]
    ).execute()

    messages = results.get("messages", [])

    if not messages:
        return []

    emails = []
    for msg in messages:
        email_data = parse_email(service, msg["id"])
        if email_data:
            emails.append(email_data)

    return emails


def parse_email(service, msg_id):
    """Extract sender, subject, and body from a single email."""
    try:
        msg = service.users().messages().get(
            userId="me",
            id=msg_id,
            format="full"
        ).execute()

        headers = msg["payload"]["headers"]

        # Extract subject and sender
        subject = next((h["value"] for h in headers if h["name"] == "Subject"), "No Subject")
        sender  = next((h["value"] for h in headers if h["name"] == "From"), "Unknown")
        date    = next((h["value"] for h in headers if h["name"] == "Date"), "Unknown")

        # Extract body
        body = extract_body(msg["payload"])

        return {
            "id": msg_id,
            "sender": sender,
            "subject": subject,
            "date": date,
            "body": body[:1500]  # Limit to 1500 chars to save tokens
        }

    except Exception as e:
        print(f"Error parsing email: {e}")
        return None


def extract_body(payload):
    """Recursively extract plain text body from email payload."""
    if "parts" in payload:
        for part in payload["parts"]:
            if part["mimeType"] == "text/plain":
                data = part["body"].get("data", "")
                return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
        # Recurse if nested
        for part in payload["parts"]:
            result = extract_body(part)
            if result:
                return result

    elif payload.get("mimeType") == "text/plain":
        data = payload["body"].get("data", "")
        return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")

    return "No body available"