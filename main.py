import schedule
import time
from agent.runner import run_agent
from config.settings import PUNCH_IN_TIME

print(f"⏰ Morning Agent started. Briefing scheduled at {PUNCH_IN_TIME} every day.")
print("   (Press Ctrl+C to stop)\n")

# Schedule the agent
schedule.every().day.at(PUNCH_IN_TIME).do(run_agent)

run_agent() # Run immediately on startup

# Keep the script running
# while True:
#     schedule.run_pending()
#     time.sleep(30)  # Check every 30 seconds