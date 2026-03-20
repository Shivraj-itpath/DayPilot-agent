from datetime import datetime
from agent.gmail_tool import fetch_emails
from agent.calendar_tool import fetch_events
from agent.llm import analyze, chat
from config.settings import MAX_EMAILS, HOURS_LOOKBACK, CALENDAR_ID, HOURS_AHEAD


def run_agent():
    """
    The orchestrator.
    
    Notice the clear phases:
    1. Fetch all data (tools run here, LLM is not involved yet)
    2. Send all data to LLM at once (one combined API call)
    3. Enter conversation loop (LLM keeps full context)
    
    This separation is important — data fetching and 
    LLM reasoning are two distinct responsibilities.
    """

    print("\n" + "=" * 52)
    print(f"   🌅 MORNING BRIEFING — {datetime.now().strftime('%I:%M %p, %d %b %Y')}")
    print("=" * 52)

    # ── Phase 1: Run All Tools ───────────────────────
    # Tools run first — before LLM is even involved
    # This is the "Observe" step in the agent loop

    print(f"\n📬 Fetching emails from the last {HOURS_LOOKBACK} hours...")
    emails = fetch_emails(hours_lookback=HOURS_LOOKBACK, max_emails=MAX_EMAILS)
    print(f"   ✅ {len(emails)} emails fetched")

    print(f"\n📅 Fetching calendar events for the next {HOURS_AHEAD} hours...")
    events = fetch_events(calendar_id=CALENDAR_ID, hours_ahead=HOURS_AHEAD)
    print(f"   ✅ {len(events)} events fetched")

    # ── Phase 2: LLM Analyzes Combined Data ─────────
    # Now we hand everything to the LLM in one shot
    # This is the "Think" step in the agent loop

    print(f"\n🤖 Analyzing...\n")
    briefing, chat_history = analyze(emails, events)

    print(briefing)
    print("\n" + "=" * 52)
    print("   Have a productive day! 🚀")
    print("=" * 52)

    # ── Phase 3: Conversation Loop ───────────────────
    # The "Act" step — agent responds to your questions
    # Emails + calendar stay in context the entire time

    print("\n💬 Ask me anything about your emails or meetings.")
    print("   Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("\n👋 See you tomorrow!\n")
            break

        reply, chat_history = chat(chat_history, user_input)
        print(f"\nAgent: {reply}\n")