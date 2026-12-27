"""Pytest hooks shared by all the tests."""

import os
from collections import Counter

# Well above the usual number of warnings (under 400), to only alert when something has changed
MAX_WARNINGS = 1_000


def pytest_terminal_summary(terminalreporter):
    """Alert on GitHub Actions, without failing, when the tests raise a large number of warnings."""
    warnings = terminalreporter.stats.get("warnings", [])
    if "GITHUB_ACTIONS" not in os.environ or len(warnings) <= MAX_WARNINGS:
        return

    title = f"The tests raised {len(warnings):,} warnings"
    # Each message is "<file>:<line>: <category>: <text>", followed by the source line
    counts = Counter(warning.message.strip().split("\n")[0] for warning in warnings)

    terminalreporter.ensure_newline()
    terminalreporter.write_line(
        f"::warning title={title}::Expected at most {MAX_WARNINGS:,}, "
        "see the job summary for the most common ones"
    )
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a", encoding="utf-8") as summary:
            summary.write(f"### {title}\n\n```\n")
            for message, count in counts.most_common(20):
                summary.write(f"{count:>7,}  {message[:300]}\n")
            summary.write("```\n")
