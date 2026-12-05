"""Synthetic benchmark prompts. No real data of any kind."""
WORDS = ("the quick brown fox river market lantern bridge orchard copper violin "
         "harbor meadow winter signal ledger pottery compass thistle granite").split()

LONG_DOC = " ".join(
    f"Entry {i}: The fictional village of Marlow Reach recorded that the {WORDS[i % 19]} committee "
    f"met near the {WORDS[(i * 7) % 19]} on day {i} and approved budget item {i * 13 % 97} "
    f"for the {WORDS[(i * 3) % 19]} project."
    for i in range(1, 61)
)

PROMPTS = {
    "chat": "Hi! I'm planning a relaxed weekend. Can you suggest some ideas for how to spend a quiet Saturday at home?",
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and three unit tests.",
    "math": "Solve step by step: a train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed for the whole trip, and how long would 400 km take at that speed?",
    "summary": "Summarize in 5 bullet points: Solar panels convert sunlight into electricity using photovoltaic cells. Installation costs have fallen sharply over the last decade, while efficiency has risen. Output varies with weather, so many homes add batteries. Grid operators must balance variable supply with demand, often using gas plants, hydro, or storage. Policy incentives such as tax credits and feed-in tariffs shaped adoption in many countries, though subsidy changes sometimes slowed installation.",
    "extraction": "Extract all names, dates and amounts as JSON from: 'On 12 March 2026, Alice Brown paid 450 USD to Carlos Mendes for the bicycle. On 20 March 2026, Carlos Mendes sent 75 USD to Dana Lee for repairs.'",
    "long": LONG_DOC + "\n\nQuestion: Which items were approved on days 10, 25 and 40, and which committee was involved in each? Answer briefly.",
}
