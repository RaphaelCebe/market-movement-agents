"""CLI: run the full multi-agent investigation for one day and write outputs/reports/<date>.md|json + traces."""
import argparse

from mma.runner import Investigator

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("date", help="YYYY-MM-DD")
    day = Investigator().run_day(p.parse_args().date)
    print(open(f"outputs/reports/{day['date']}.md", encoding="utf-8").read())
    print("Totals:", day["totals"])
