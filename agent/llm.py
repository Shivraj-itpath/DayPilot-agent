import os
from datetime import datetime
from groq import Groq
from dotenv import load_dotenv
from config.settings import GROQ_MODEL

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def build_context_block(emails, events):
    """Build combined calendar + email context for LLM."""

    if events:
        events_block = "📅 TODAY'S MEETINGS & EVENTS:\n"
        for i, event in enumerate(events, 1):
            events_block += f"\nEvent {i}: {event['title']}"
            events_block += f"\n  Time: {event['start']} → {event['end']}"
            if event['location']:
                events_block += f"\n  Location: {event['location']}"
            if event['attendees']:
                events_block += f"\n  Attendees: {', '.join(event['attendees'])}"
            events_block += "\n---"
    else:
        events_block = "📅 TODAY'S MEETINGS: No meetings scheduled.\n"

    if emails:
        emails_block = "\n\n📬 NEW EMAILS (unseen):\n"
        for i, email in enumerate(emails, 1):
            emails_block += f"""
                Email {i}:
                From: {email['sender']}
                Subject: {email['subject']}
                Date: {email['date']}
                Body: {email['body']}
                ---"""
    else:
        emails_block = "\n\n📬 NEW EMAILS: No new emails since last briefing.\n"

    return events_block + emails_block


def analyze(new_emails, events, todo_emails):
    """Analyze new emails + calendar + pending todos together.
    
    Three data sources go into this prompt:
    1. new_emails  → for the briefing section
    2. events      → for the calendar section
    3. todo_emails → for the To-Do section (past + present pending items)
    
    Each source has a different job in the output.
    The LLM sees all three and reasons across them.
    """

    context = build_context_block(new_emails, events)

    # Format pending todos for the prompt
    today = datetime.now().strftime("%A, %d %B %Y")

    if todo_emails:
        todos_block = f"\n\n📋 PENDING ITEMS FROM MEMORY (today is {today}):\n"
        for i, email in enumerate(todo_emails, 1):
            todos_block += f"""
                Item {i}:
                ID: {email['id']}
                From: {email['sender']}
                Subject: {email['subject']}
                Date received: {email['date']}
                Status: {email['status']}
                Content: {email['body']}
                ---"""
    else:
        todos_block = "\n\n📋 PENDING ITEMS: No pending items in memory.\n"

    system_prompt = """You are a smart executive assistant.
        You have access to the user's new emails, calendar, and pending items from memory.
        Today's date is provided — use it to reason about deadlines and relevance.
        Be concise, direct, and actionable."""

    user_prompt = f"""I just arrived at the office.
        Here is everything you need to build my morning briefing:

        {context}
        {todos_block}

        Give me a structured morning briefing with these sections:

        📅 MEETINGS TODAY
        List each meeting. If any pending item or new email 
        relates to a meeting — flag it explicitly.

        📬 NEW EMAILS
        Only emails from the NEW EMAILS section above.
        🔴 HIGH PRIORITY — action needed today
        🟡 MEDIUM PRIORITY — should read, less urgent
        🟢 LOW / FYI — can ignore for now

        📋 TO-DO LIST
        Based on PENDING ITEMS + any new emails needing action.
        Use today's date to reason — skip items whose deadlines 
        have clearly passed. Rank by urgency.
        Include the email ID in brackets for each item like [ID: xxx]
        so the user can reference them.

        Keep each section tight and actionable.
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


def detect_status_update(user_input):
    """Detect if the user wants to update an email's status.
    
    Instead of making the user type exact commands,
    we let them speak naturally and the LLM figures out intent.
    
    Returns a dict if status update detected:
      {"email_id": "...", "new_status": "..."}
    Returns None if no status update intended.
    
    Why a separate LLM call for this?
    Mixing intent detection with conversation response
    creates messy, unreliable behaviour.
    One job per call = cleaner results.
    """

    prompt = f"""Analyze this message and determine if the user wants to update the status of an email task.

        Message: "{user_input}"

        If they want to update a status, extract:
        1. The email ID (shown in brackets like [ID: abc123] in the briefing)
        2. The new status — map their intent to exactly one of:
            done / archived / snoozed / watching / delegated / pending

        Respond in this exact JSON format if a status update is detected:
        {{"email_id": "the_id_here", "new_status": "status_here"}}

        Respond with exactly this if NO status update is detected:
        {{"email_id": null, "new_status": null}}

        Only respond with the JSON. Nothing else."""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    import json
    try:
        result = json.loads(response.choices[0].message.content.strip())
        if result["email_id"] and result["new_status"]:
            return result
        return None
    except Exception:
        return None


def chat(messages, user_input, collection):
    """Continue conversation with full context + memory search.
    
    Every chat message now:
    1. Searches memory for relevant past emails
    2. Injects them into the conversation
    3. LLM answers with full historical context
    
    The user never needs to ask "search my past emails"
    It happens automatically on every message.
    """
    from agent.memory_tool import search_emails

    # Always search memory for relevant past emails
    relevant_emails = search_emails(collection, user_input)

    if relevant_emails:
        memory_context = "\n\n📚 RELEVANT EMAILS FROM MEMORY:\n"
        for i, email in enumerate(relevant_emails, 1):
            memory_context += f"""
                Email {i} (similarity: {email['similarity']}, status: {email['status']}):
                From: {email['sender']}
                Subject: {email['subject']}
                Date: {email['date']}
                Content: {email['body']}
                ---"""
        # Inject memory into user message transparently
        # The LLM sees both the question AND relevant history
        augmented_input = f"""{user_input}

    [Context from your email memory:{memory_context}]"""
    else:
        augmented_input = user_input

    messages.append({"role": "user", "content": augmented_input})

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages
    )

    reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": reply})

    return reply, messages