"""The 4 trace tasks (tools/trace.sh): name, user prompt, thinking on."""
TASKS = [  # tools/trace.sh's 4 tasks
    ("story", "Write a long, detailed story about a lighthouse keeper who finds a ship with no crew.", False),
    ("code", "Write a complete Python module that implements an LRU cache with TTL expiry, thread safety, and unit tests using unittest. Explain each part.", False),
    ("math", "A tank fills through pipe A in 6 hours and through pipe B in 9 hours; pipe C drains it in 12 hours. All three open at 8:00 with the tank one quarter full. When is it full? Then generalise the method.", True),
    ("tools", "Plan a 5-day trip to Kyoto for two people in spring. Give the plan as a JSON object with days, places, times, costs in yen and transport, then summarise it.", False),
]
