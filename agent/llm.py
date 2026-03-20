import os
from groq import Groq
from dotenv import load_dotenv
from config.settings import GROQ_MODEL

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def build_context_block(emails, events):
    """Build the combined context block for the LLM.
    
    This function is the heart of multi-tool orchestration.
    It takes raw data from two tools and structures it into
    a prompt that helps the LLM reason across both.
    
    Think of it like preparing a briefing document for
    a human assistant — structure matters enormously.
    """

    # ── Calendar block ────────────────────────────
    if events:
        events_block = "📅 TODAY'S MEETINGS & EVENTS:\n"
        for i, event in enumerate(events, 1):
            events_block += f"""
Event {i}: {event['title']}
  Time: {event['start']} → {event['end']}"""
            if event['location']:
                events_block += f"\n  Location: {event['location']}"
            if event['attendees']:
                events_block += f"\n  Attendees: {', '.join(event['attendees'])}"
            if event['description']:
                events_block += f"\n  Notes: {event['description']}"
            events_block += "\n---"
    else:
        events_block = "📅 TODAY'S MEETINGS: No meetings scheduled in the next 10 hours.\n"

    # ── Email block ───────────────────────────────
    if emails:
        emails_block = "\n\n📬 INBOX EMAILS (last 16 hours):\n"
        for i, email in enumerate(emails, 1):
            emails_block += f"""
Email {i}:
  From: {email['sender']}
  Subject: {email['subject']}
  Date: {email['date']}
  Body: {email['body']}
---"""
    else:
        emails_block = "\n\n📬 INBOX: No new emails.\n"

    return events_block + emails_block


def analyze(emails, events):
    """Analyze emails + calendar events together.
    
    Returns the briefing AND the chat history.
    Chat history is what makes follow-up questions work —
    the LLM sees the full conversation on every call.
    """

    context = build_context_block(emails, events)

    system_prompt = """You are a smart executive assistant. 
You have access to the user's emails AND calendar for today.
Your job is to:
1. Help them understand what needs attention
2. Connect emails to relevant meetings when applicable
3. Give clear, actionable priorities
Be concise, direct, and focused on what matters most."""

    user_prompt = f"""I just arrived at the office. 
Here is my day so far:

{context}

Give me a structured morning briefing:

📅 MEETINGS TODAY — list each meeting and anything 
   I should know beforehand (check if any email 
   relates to an upcoming meeting)

🔴 HIGH PRIORITY EMAILS — needs action today
🟡 MEDIUM PRIORITY EMAILS — should read, less urgent  
🟢 LOW / FYI — newsletters, notifications, can ignore

📋 TOP 3 ACTIONS FOR TODAY — the 3 most important 
   things I should do first, based on BOTH emails 
   and meetings combined
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt}
    ]

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages
    )

    briefing = response.choices[0].message.content
    messages.append({"role": "assistant", "content": briefing})

    return briefing, messages


def chat(messages, user_input):
    """Continue the conversation — emails + calendar stay in context."""
    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages
    )

    reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": reply})

    return reply, messages