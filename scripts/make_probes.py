"""Write dataset/probes.jsonl: 20 synthetic, already anonymized articles used to check a custom model (the probe run).
They are made of invented, neutral sentences (no real article text), 117-225 words each, with the placeholders of the
anonymization. Deterministic: the same file every time.  Usage: python scripts/make_probes.py"""
import json
import random
from pathlib import Path

SENTENCES = [
    "The city council approved the new budget on Tuesday after a debate that lasted more than four hours.",
    "Officials said the plan would add funding for road repairs, public transport and two new libraries.",
    "Several residents spoke during the public comment period, most of them in favour of the proposal.",
    "A spokesperson for the mayor said the vote showed broad support across the different districts.",
    "Critics argued that the plan relied on revenue estimates that may prove too optimistic.",
    "According to a report released last week, unemployment in the region fell to its lowest level in a decade.",
    "Economists cautioned that the figures could be revised once more data become available.",
    "The governor's office announced that it would review the findings before the end of the month.",
    "Lawmakers from both parties said they expected the bill to reach the floor before the summer recess.",
    "The legislation would expand access to health insurance for an estimated two hundred thousand people.",
    "Supporters of the measure held a rally outside the state capitol on Monday morning.",
    "Opponents said the costs had not been fully explained and called for further hearings.",
    "In an interview with [OUTLET], the senator said negotiations were continuing behind closed doors.",
    "[AUTHOR] contributed reporting.",
    "The minister told reporters that the agreement would be signed at a summit next week.",
    "Diplomats from several countries have been meeting regularly to settle the remaining questions.",
    "The talks were described as constructive, although no timetable has been made public.",
    "Analysts noted that similar agreements in the past took years to be implemented.",
    "The election commission confirmed that turnout reached sixty-two percent, slightly above the previous vote.",
    "Counting continued late into the night in the districts with the largest number of postal ballots.",
    "Both candidates thanked their supporters and said they would wait for the official results.",
    "The court is expected to issue its ruling on the case in the coming weeks.",
    "Lawyers for the plaintiffs said the decision could affect thousands of similar claims.",
    "The company said in a statement that it would cooperate fully with the investigation.",
    "Shares of the company fell after the announcement, before recovering later in the day.",
    "The agency said it had received more than nine hundred comments on the draft rule.",
    "Environmental groups welcomed the decision but said more needed to be done.",
    "The report recommends stricter limits on emissions from power plants built before the year two thousand.",
    "Farmers in the region have faced a third consecutive year of below-average rainfall.",
    "Local schools will remain closed on Friday because of the storm warning issued by forecasters.",
    "Emergency services urged residents to avoid unnecessary travel until the roads were cleared.",
    "The hospital said it had opened an additional ward to handle the increase in admissions.",
    "Health officials recommended that people over sixty receive the updated vaccine this autumn.",
    "The university announced a new scholarship program for students from rural areas.",
    "Teachers' unions said they would continue negotiating over pay and class sizes.",
    "The police department released new figures showing a decline in reported burglaries.",
    "Community leaders called for more investment in youth programs and public housing.",
    "For more coverage, visit [URL] or write to [EMAIL].",
    "The debate is likely to continue as the next budget cycle approaches.",
    "It remains unclear whether the proposal will win enough votes to pass.",
]


def main():
    rng = random.Random(20261112)
    out = Path(__file__).resolve().parents[1] / "dataset" / "probes.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        for i in range(20):
            k = rng.randint(9, 16)
            text = " ".join(rng.sample(SENTENCES, k))
            title = rng.choice(SENTENCES).split(",")[0].rstrip(".")
            f.write(json.dumps({"probe_id": f"probe-{i + 1:02d}", "title": title, "text": text}) + "\n")
    print(out)


if __name__ == "__main__":
    main()
