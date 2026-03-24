from datetime import datetime
from agent.gmail_tool import fetch_emails
from agent.calendar_tool import fetch_events
from agent.memory_tool import (
    initialize_memory,
    is_email_new,
    store_email,
    get_pending_todos,
    update_status
)
from agent.llm import analyze, chat, detect_status_update
from config.settings import MAX_EMAILS, HOURS_LOOKBACK, CALENDAR_ID, HOURS_AHEAD


def run_agent():
    """
    Orchestrator — now with memory.

    Phase 1: Initialize memory (connect to Chroma)
    Phase 2: Fetch data from all tools
    Phase 3: Separate new emails from seen emails
    Phase 4: Store new emails in memory
    Phase 5: Get pending todos from memory
    Phase 6: LLM analyzes new emails + calendar + todos
    Phase 7: Conversation loop with memory search
    """

    print("\n" + "=" * 52)
    print(f"   🌅 MORNING BRIEFING — {datetime.now().strftime('%I:%M %p, %d %b %Y')}")
    print("=" * 52)

    # ── Phase 1: Initialize Memory ───────────────────
    collection = initialize_memory()

    # ── Phase 2: Fetch From All Tools ────────────────
    print(f"\n📬 Fetching emails from the last {HOURS_LOOKBACK} hours...")
    all_emails = fetch_emails(hours_lookback=HOURS_LOOKBACK, max_emails=MAX_EMAILS)
    print(f"   ✅ {len(all_emails)} emails fetched")

    print(f"\n📅 Fetching calendar events...")
    events = fetch_events(calendar_id=CALENDAR_ID, hours_ahead=HOURS_AHEAD)
    print(f"   ✅ {len(events)} events fetched")

    # ── Phase 3: Separate New vs Seen ────────────────
    # This is the deduplication step.
    # new_emails → goes into briefing + gets stored
    # seen_emails → skipped for briefing entirely
    new_emails = []
    seen_count = 0

    for email in all_emails:
        if is_email_new(collection, email["id"]):
            new_emails.append(email)
        else:
            seen_count += 1

    print(f"\n🔍 Deduplication: {len(new_emails)} new, {seen_count} already seen")

    # ── Phase 4: Store New Emails ─────────────────────
    # Store BEFORE analysis so if agent crashes mid-run,
    # emails are already saved and won't re-appear tomorrow
    for email in new_emails:
        store_email(collection, email)

    print(f"   ✅ {len(new_emails)} new emails stored in memory")

    # ── Phase 5: Get Pending Todos ────────────────────
    # Pull ALL pending items from memory
    # This includes today's new emails + past unresolved items
    todo_emails = get_pending_todos(collection)
    print(f"\n📋 {len(todo_emails)} pending items found in memory")

    # ── Phase 6: LLM Analysis ────────────────────────
    print(f"\n🤖 Analyzing...\n")
    briefing, chat_history = analyze(new_emails, events, todo_emails)

    print(briefing)
    print("\n" + "=" * 52)
    print("   Have a productive day! 🚀")
    print("=" * 52)

    # ── Phase 7: Conversation Loop ───────────────────
    print("\n💬 Ask me anything. I'll search your email history automatically.")
    print("   To update a status, say things like:")
    print("   'mark [ID: xyz] as done' or 'archive the HR email'")
    print("   Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("\n👋 See you tomorrow!\n")
            break

        # Check if user wants to update a status
        # This runs BEFORE the normal chat response
        status_update = detect_status_update(user_input)

        if status_update:
            success, message = update_status(
                collection,
                status_update["email_id"],
                status_update["new_status"]
            )
            print(f"\nAgent: ✅ {message}\n")
            continue

        # Normal conversation with memory search
        reply, chat_history = chat(chat_history, user_input, collection)
        print(f"\nAgent: {reply}\n")